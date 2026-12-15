"""Evaluate obstacle policies on matched speeds and obstacle dimensions."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.asset_zoo.robots.direct_drive_d1h.d1h_constants import D1H_WHEEL_GEOMS
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from d1h_obstacles.stairs import EXIT_X as STAIRS_EXIT_X
from d1h_obstacles.stairs import make_stairs_env
from d1h_obstacles.train import (
    DEFAULT_SIZE,
    EXIT_X,
    bar_contact,
    both_wheels_on_step,
    make_env,
)
from d1h_walk_turn.train import make_agent

SIZES = {"step": (0.020, 0.025, 0.030), "bar": (0.44, 0.46, 0.48)}
SPEEDS = (0.32, 0.40, 0.48)
REPEATS = 16
SECONDS = 7.2


def landing_metrics(
    qpos: np.ndarray,
    velocity: np.ndarray,
    contacts: np.ndarray,
    command: np.ndarray,
    step_dt: float,
    front_x: float = 0.0,
) -> dict[str, np.ndarray]:
    """Measure speed and tilt from the first paired wheel support on the platform."""
    dt = 2.0 * step_dt
    first_support = contacts[1::2] & (qpos[1:, :, 0] > front_x + 0.17)
    landed = first_support.any(axis=0)
    landed_frame = first_support.argmax(axis=0) + 1
    frames = np.arange(len(qpos))[:, None]
    since_landing = (frames - landed_frame) * dt
    in_window = landed & (since_landing >= 0.0) & (since_landing < 1.0)
    error = velocity - command
    count = in_window.sum(axis=0).clip(min=1)
    roll_pitch = np.rad2deg(
        np.arccos(
            np.clip(1.0 - 2.0 * (qpos[..., 4] ** 2 + qpos[..., 5] ** 2), -1.0, 1.0)
        )
    )
    settled = (np.abs(error) <= 0.10) & (roll_pitch <= 9.0) & (since_landing >= 0.0)
    window = round(0.6 / dt)
    sustained = np.lib.stride_tricks.sliding_window_view(settled, window, axis=0).all(
        axis=-1
    )
    return {
        "landing_peak_speed_m_s": np.where(in_window, velocity, -np.inf).max(axis=0),
        "landing_speed_rmse_m_s": np.sqrt(
            np.where(in_window, error**2, 0.0).sum(axis=0) / count
        ),
        "landing_tilt_rms_deg": np.sqrt(
            np.where(in_window, roll_pitch**2, 0.0).sum(axis=0) / count
        ),
        "time_to_stable_s": np.where(
            sustained.any(axis=0),
            (sustained.argmax(axis=0) - landed_frame) * dt,
            np.nan,
        ),
    }


@torch.inference_mode()
def evaluate(
    task: str,
    size: float,
    checkpoint: Path,
    device: str,
    output: Path,
    replay_size: float | None = None,
    hop_reference: Path | None = None,
    replay_speed: float = 0.40,
    seed: int = 3276,
    step_depth: float | None = None,
    baseline_on_stairs: bool = False,
) -> list[dict]:
    if step_depth is None:
        cfg = make_env(
            task,
            size,
            REPEATS * len(SPEEDS),
            speed=(0.40, 0.40),
            evaluation=True,
            hop_reference=hop_reference,
        )
    else:
        cfg = make_stairs_env(
            REPEATS * len(SPEEDS),
            hop_reference,
            step_depth,
            baseline=baseline_on_stairs,
            evaluation=True,
        )
    cfg.seed = seed
    duration = SECONDS if step_depth is None else 8.4
    cfg.episode_length_s = duration + 0.4
    env = ManagerBasedRlEnv(cfg, device=device)
    agent = make_agent()
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    try:
        runner = MjlabOnPolicyRunner(wrapped, asdict(agent), device=device)
        runner.load(str(checkpoint), map_location=device)
        policy = runner.get_inference_policy(device=device)
        env.reset(seed=cfg.seed)
        vx = torch.tensor(SPEEDS, device=device).repeat_interleave(REPEATS)
        env.command_manager.get_command("twist")[:, 0] = vx
        env.observation_manager.compute(update_history=True)
        obs = wrapped.get_observations()
        robot = env.scene["robot"].data
        if step_depth is not None:
            wheel_ids, _ = env.scene["robot"].find_geoms(D1H_WHEEL_GEOMS)

        qpos_frames = [env.sim.data.qpos.clone()]
        velocity_frames = [robot.root_link_lin_vel_w[:, 0].clone()]
        active_frames = [torch.ones_like(vx, dtype=torch.bool)]
        position_frames, contact_frames = [], []
        lower_frames = []
        steps = round(duration / env.step_dt)
        active = active_frames[0].clone()
        failures = {
            name: torch.zeros_like(active)
            for name in ("fell_over", "low_base", "left_course")
        }
        for step in range(steps):
            obs, _, done, _ = wrapped.step(policy(obs))
            hit_or_support = (
                bar_contact(env) if task == "bar" else both_wheels_on_step(env)
            )
            contact_frames.append(hit_or_support)
            if step_depth is not None:
                wheel_pos = robot.geom_pos_w[:, wheel_ids]
                lower_frames.append(
                    (env.scene["wheel_on_lower_step"].data.found > 0)
                    & (wheel_pos[..., 0] >= -0.01)
                    & (wheel_pos[..., 0] <= step_depth + 0.025)
                    & (wheel_pos[..., 2] >= size + 0.06)
                )
            position_frames.append(robot.root_link_pos_w.clone())
            for name, seen in failures.items():
                seen |= active & env.termination_manager.get_term(name)
            active &= ~done.bool()
            active_frames.append(active.clone())
            if (step + 1) % 2 == 0:
                qpos_frames.append(env.sim.data.qpos.clone())
                velocity_frames.append(robot.root_link_lin_vel_w[:, 0].clone())
            if done.any():
                env.reset(env_ids=done.nonzero().flatten())
                obs = wrapped.get_observations()

        qpos = torch.stack(qpos_frames).cpu().numpy()
        velocity = torch.stack(velocity_frames).cpu().numpy()
        alive = torch.stack(active_frames[1:]).cpu().numpy()
        was_alive = torch.stack(active_frames[:-1]).cpu().numpy()
        positions = torch.stack(position_frames).cpu().numpy()
        contacts = torch.stack(contact_frames).cpu().numpy()
        x, y, z = positions.transpose(2, 0, 1)
        exited = (
            (x > (EXIT_X if step_depth is None else STAIRS_EXIT_X))
            & (np.abs(y) < 0.30)
            & alive
        )
        finish = exited.any(axis=0)
        exit_index = exited.argmax(axis=0)
        exit_time = np.where(finish, (exit_index + 1) * env.step_dt, np.nan)
        if task == "step":
            supported_on_top = contacts & alive & (x > 0.30 + (step_depth or 0.0))
            maneuver = supported_on_top.sum(axis=0) >= round(0.18 / env.step_dt)
            platform_height = size if step_depth is None else 2.0 * size
            recovered = ((z >= 0.38 + platform_height) & exited).any(axis=0)
            contacted_bar = np.zeros_like(finish)
        else:
            lowered_at_bar = (np.abs(x) < 0.13) & (z <= 0.392) & alive
            maneuver = lowered_at_bar.any(axis=0)
            recovered = ((z >= 0.42) & exited).any(axis=0)
            contacted_bar = (contacts & was_alive).any(axis=0)
        success = finish & maneuver & recovered & ~contacted_bar & alive[-1]
        status_index = exit_index + round(1.0 / env.step_dt)
        settled_one_second = (
            finish
            & maneuver
            & recovered
            & ~contacted_bar
            & (status_index < steps)
            & alive[status_index.clip(max=steps - 1), np.arange(len(finish))]
        )
        failed_by = {name: flags.cpu().numpy() for name, flags in failures.items()}
        under_obstacle = (np.abs(x) < 0.13) & alive
        under_min = np.where(under_obstacle, z, np.inf).min(axis=0)
        near_obstacle = np.abs(qpos[:, :, 0]) < 0.45
        peak_climb_speed = np.where(near_obstacle, velocity, 0.0).max(axis=0)
        landing = (
            landing_metrics(
                qpos,
                velocity,
                contacts,
                vx.cpu().numpy(),
                env.step_dt,
                front_x=step_depth or 0.0,
            )
            if task == "step"
            else {}
        )
        rows = []
        if lower_frames:
            lower = torch.stack(lower_frames).cpu().numpy() & was_alive[..., None]
            top_arrival = np.logical_or.accumulate(
                contacts & (x > step_depth + 0.08), axis=0
            )
            lower &= ~top_arrival[..., None]
            lower_any = lower.any(axis=(0, 2))
            paired_lower = lower.all(axis=2)
            lower_both = paired_lower.any(axis=0)
            lower_held = (paired_lower[1:] & paired_lower[:-1]).any(axis=0)
        for index, speed in enumerate(SPEEDS):
            ids = slice(index * REPEATS, (index + 1) * REPEATS)
            successful = success[ids]
            crossed = (finish & maneuver)[ids]
            lowered = under_min[ids][success[ids] & np.isfinite(under_min[ids])]
            time = (
                float(np.median(exit_time[ids][successful]))
                if successful.any()
                else None
            )
            rows.append(
                dict(
                    task=task,
                    obstacle_m=size,
                    command_m_s=speed,
                    succeeded=int(successful.sum()),
                    trials=REPEATS,
                    finished=int(finish[ids].sum()),
                    finished_on_wheels=int(crossed.sum()),
                    held_one_second_after_exit=int(settled_one_second[ids].sum()),
                    fell_or_left=int((~alive[-1, ids]).sum()),
                    fell_over=int(failed_by["fell_over"][ids].sum()),
                    low_base=int(failed_by["low_base"][ids].sum()),
                    left_course=int(failed_by["left_course"][ids].sum()),
                    maneuver=int(maneuver[ids].sum()),
                    recovered=int(recovered[ids].sum()),
                    bar_contacts=int(contacted_bar[ids].sum())
                    if task == "bar"
                    else None,
                    median_exit_s=time,
                    median_peak_climb_speed_m_s=float(
                        np.median(peak_climb_speed[ids][crossed])
                    )
                    if crossed.any()
                    else None,
                    median_farthest_x_m=float(
                        np.median(
                            np.where(was_alive[:, ids], x[:, ids], -np.inf).max(axis=0)
                        )
                    ),
                    median_lowest_root_at_obstacle_m=float(np.median(lowered))
                    if lowered.size
                    else None,
                )
            )
            for metric, samples in landing.items():
                usable = samples[ids][successful & np.isfinite(samples[ids])]
                rows[-1][f"median_{metric}"] = (
                    float(np.median(usable)) if usable.size else None
                )
            if step_depth is not None:
                rows[-1].update(
                    step_depth_m=step_depth,
                    lower_tread_any_wheel=int(lower_any[ids].sum()),
                    lower_tread_both_wheels=int(lower_both[ids].sum()),
                    lower_tread_both_at_least_40ms=int(lower_held[ids].sum()),
                    succeeded_with_both_on_lower=int(
                        (lower_both[ids] & successful).sum()
                    ),
                )
            if (
                size == (DEFAULT_SIZE[task] if replay_size is None else replay_size)
                and speed == replay_speed
            ):
                # Prefer a successful rollout closest to the median crossing time.
                if successful.any():
                    times = np.abs(exit_time[ids] - time)
                    pick = int(np.where(successful, times, np.inf).argmin())
                else:
                    pick = int(
                        np.where(alive[:, ids], x[:, ids], -np.inf).max(axis=0).argmax()
                    )
                sample = index * REPEATS + pick
                frame_count = int(was_alive[:, sample].sum()) // 2 + 1
                np.savez_compressed(
                    output / f"{task}.npz",
                    qpos=qpos[:frame_count, sample],
                    vx=velocity[:frame_count, sample],
                    obstacle_m=size,
                    command_m_s=speed,
                    fps=1 / (2 * env.step_dt),
                    succeeded=success[sample],
                    bar_contact=contacted_bar[sample],
                    exit_s=exit_time[sample],
                    step_depth=step_depth or 0.0,
                    lower_tread_both=lower_both[sample]
                    if step_depth is not None
                    else False,
                )
        for row in rows:
            print(row, flush=True)
        return rows
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--task", choices=DEFAULT_SIZE)
    parser.add_argument("--checkpoint", default="model_499.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hop-reference", type=Path)
    parser.add_argument("--step-depth", type=float)
    parser.add_argument("--baseline-on-stairs", action="store_true")
    parser.add_argument("--seed", type=int, default=3276)
    parser.add_argument("--replay-speed", type=float, choices=SPEEDS, default=0.40)
    parser.add_argument("--nominal-only", action="store_true")
    parser.add_argument(
        "--size", type=float, help="Test only this obstacle size in meters"
    )
    args = parser.parse_args()
    if args.step_depth is not None and (
        args.task != "step"
        or args.size != 0.10
        or args.hop_reference is None
        or args.step_depth <= 0
    ):
        parser.error("--step-depth needs --task step --size 0.10 and --hop-reference")
    if args.baseline_on_stairs and args.step_depth is None:
        parser.error("--baseline-on-stairs needs --step-depth")
    if args.hop_reference is not None and (args.task != "step" or args.size != 0.10):
        parser.error("--hop-reference needs --task step --size 0.10")
    if args.size is not None and (
        args.task is None or args.nominal_only or args.size <= 0
    ):
        parser.error(
            "--size needs --task and a positive value and cannot use --nominal-only"
        )
    output = args.run / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    tasks = (args.task,) if args.task else DEFAULT_SIZE
    for task in tasks:
        checkpoint = args.run / task / args.checkpoint
        sizes = (
            (args.size,)
            if args.size is not None
            else (DEFAULT_SIZE[task],)
            if args.nominal_only
            else SIZES[task]
        )
        rows = []
        for size in sizes:
            rows.extend(
                evaluate(
                    task,
                    size,
                    checkpoint,
                    args.device,
                    output,
                    replay_size=args.size,
                    hop_reference=args.hop_reference,
                    replay_speed=args.replay_speed,
                    seed=args.seed,
                    step_depth=args.step_depth,
                    baseline_on_stairs=args.baseline_on_stairs,
                )
            )
        with (output / f"{task}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
