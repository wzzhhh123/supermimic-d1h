"""Compare checkpoints at shared turning commands and save replay trajectories."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from train import PRESETS, make_agent, make_env

CASES = tuple(
    (forward, sign * yaw)
    for forward, yaw in (
        (1.0, 3.0),
        (0.9, 2.7),
        (0.9, 3.3),
        (1.1, 2.7),
        (1.1, 3.3),
        (0.7, 2.2),
        (1.3, 3.8),
    )
    for sign in (1, -1)
)
REPEATS = 12
SECONDS = 8.0
WARMUP_SECONDS = 2.0
VX_TOL = 0.15
YAW_TOL = 0.35
REPLAY_CASES = {
    (1.0, 3.0): "left",
    (1.0, -3.0): "right",
    (0.9, 2.7): "near_left",
    (1.1, -3.3): "near_right",
}


@torch.inference_mode()
def evaluate(
    label: str,
    checkpoint: Path,
    output: Path,
    device: str,
) -> tuple[list[dict], dict]:
    cfg = make_env(label, len(CASES) * REPEATS, evaluation=CASES[0])
    cfg.auto_reset = True
    cfg.seed = 2718
    env = ManagerBasedRlEnv(cfg, device=device)
    agent = make_agent()
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent), device=device)

    try:
        runner.load(str(checkpoint), map_location=device)
        policy = runner.get_inference_policy(device=device)
        command = torch.tensor(
            [(forward, 0.0, yaw) for forward, yaw in CASES], device=device
        ).repeat_interleave(REPEATS, dim=0)
        env.reset(seed=cfg.seed)
        env.command_manager.get_command("twist").copy_(command)
        env.observation_manager.compute(update_history=True)
        obs = wrapped.get_observations()
        robot = env.scene["robot"]
        duration = round(SECONDS / env.step_dt)
        warmup = round(WARMUP_SECONDS / env.step_dt)
        velocities = []
        failed = []
        qpos = [env.sim.data.qpos.clone()]
        for step in range(duration):
            obs, _, done, _ = wrapped.step(policy(obs))
            velocities.append(
                torch.stack(
                    (
                        robot.data.root_link_lin_vel_b[:, 0],
                        robot.data.root_link_ang_vel_w[:, 2],
                    ),
                    dim=-1,
                )
            )
            failed.append(done.bool())
            if (step + 1) % 2 == 0:
                qpos.append(env.sim.data.qpos.clone())

        speeds = torch.stack(velocities).cpu().numpy()
        alive = ~np.logical_or.accumulate(torch.stack(failed).cpu().numpy(), axis=0)
        qpos_array = torch.stack(qpos).cpu().numpy()
        settled, settled_alive = speeds[warmup - 1 :], alive[warmup - 1 :]
        targets = np.repeat(np.asarray(CASES), REPEATS, axis=0)
        errors = np.abs(settled - targets)
        on_target = (
            (errors[..., 0] <= VX_TOL) & (errors[..., 1] <= YAW_TOL) & settled_alive
        )

        rows = []
        for index, (forward, yaw) in enumerate(CASES):
            ids = slice(index * REPEATS, (index + 1) * REPEATS)
            survive_count = int(alive[-1, ids].sum())
            usable = settled_alive[:, ids]
            measured = settled[:, ids][usable]
            case_errors = errors[:, ids][usable]
            mean = measured.mean(axis=0).tolist() if measured.size else [None, None]
            mae = (
                case_errors.mean(axis=0).tolist() if case_errors.size else [None, None]
            )
            rows.append(
                dict(
                    preset=label,
                    target_vx=forward,
                    target_yaw=yaw,
                    completed=survive_count,
                    total=REPEATS,
                    mean_vx=mean[0],
                    mean_yaw=mean[1],
                    mae_vx=mae[0],
                    mae_yaw=mae[1],
                    on_target_pct=100 * float(on_target[:, ids].mean()),
                )
            )
            replay_name = REPLAY_CASES.get((forward, yaw))
            if replay_name is not None:
                # Use the middle-scoring repeat among those that stayed up the longest.
                active_steps = alive[:, ids].sum(axis=0)
                longest = np.flatnonzero(active_steps == active_steps.max())
                tracking = on_target[:, ids].sum(axis=0)
                ordered = longest[np.argsort(tracking[longest], kind="stable")]
                repeat = int(ordered[len(ordered) // 2])
                sample = index * REPEATS + repeat
                n_frames = int(active_steps[repeat]) // 2 + 1
                np.savez_compressed(
                    output / f"{label}_{replay_name}.npz",
                    qpos=qpos_array[:n_frames, sample],
                    speeds=np.concatenate((np.zeros((1, 2)), speeds[1::2, sample]))[
                        :n_frames
                    ],
                    target=(forward, yaw),
                    fps=1 / (2 * env.step_dt),
                    sample=repeat,
                    completed=bool(alive[-1, sample]),
                )

        return rows, dict(
            preset=label,
            completed=int(alive[-1].sum()),
            total=env.num_envs,
            on_target_pct=100 * float(on_target.mean()),
            center_on_target_pct=100 * float(on_target[:, : 2 * REPEATS].mean()),
            checkpoint_iteration=int(runner.current_learning_iteration) + 1,
        )
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="Directory containing fixed, nearby and wide"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", default="model_499.pt")
    args = parser.parse_args()
    torch.set_num_threads(2)
    trials = [
        label for label in PRESETS if (args.run / label / args.checkpoint).is_file()
    ]
    if not trials:
        parser.error(f"No {args.checkpoint} checkpoints found in {args.run}")

    output = args.run / "evaluation"
    output.mkdir(exist_ok=True)
    rows, summary = [], []
    for label in trials:
        trial_rows, trial_summary = evaluate(
            label, args.run / label / args.checkpoint, output, args.device
        )
        rows.extend(trial_rows)
        summary.append(trial_summary)
        print(json.dumps(trial_summary), flush=True)

    with (output / "velocities.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
