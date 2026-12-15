"""D1H course with two upright risers and a short intermediate tread."""

from __future__ import annotations

import argparse
import os
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.asset_zoo.robots.direct_drive_d1h.d1h_constants import D1H_WHEEL_GEOMS
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers import (
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
)
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.scripts.train import TrainConfig, run_train
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import register_mjlab_task

from d1h_obstacles.train import STAND_Z, make_env, smoothstep
from d1h_walk_turn.train import make_agent

STEP_HEIGHT = 0.10
TREAD_DEPTH = 0.15
EXIT_X = 0.80


class StairPracticeReset:
    """Start some training episodes along the optimized climb, then taper the mix."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        with np.load(cfg.params["path"]) as states:
            self.qpos = torch.as_tensor(
                states["qpos"], dtype=torch.float32, device=env.device
            )
            self.qvel = torch.as_tensor(
                states["qvel"], dtype=torch.float32, device=env.device
            )
            self.phase = torch.as_tensor(
                states["phase"], dtype=torch.float32, device=env.device
            )

    def reset(self, env_ids=None) -> None:
        del env_ids

    def __call__(
        self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, path: str
    ) -> None:
        del path
        command = env.command_manager.get_term("twist")
        command.practice_phase[env_ids] = 0.0
        fraction = max(0.15, 0.66 - env.common_step_counter / 22000.0)
        selected = env_ids[torch.rand(len(env_ids), device=env.device) < fraction]
        frames = torch.randint(len(self.phase), (len(selected),), device=env.device)
        command.practice_phase[selected] = self.phase[frames]
        env.sim.data.qpos[selected] = self.qpos[frames]
        env.sim.data.qvel[selected] = self.qvel[frames]


class StairReferenceReward:
    """Reward pose tracking during the two-step maneuver, leaving exit speed free."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        with np.load(cfg.params["path"]) as trace:
            self.poses = torch.as_tensor(
                trace["tracking"], dtype=torch.float32, device=env.device
            )
            self.dt = float(trace["dt"])
        self.joints = torch.tensor([7, 8, 9, 11, 12, 13], device=env.device)

    def reset(self, env_ids=None) -> None:
        del env_ids

    def __call__(self, env: ManagerBasedRlEnv, path: str) -> torch.Tensor:
        del path
        command = env.command_manager.get_term("twist")
        frames = (command.phase / self.dt).long().clamp(0, len(self.poses) - 1)
        reference = self.poses[frames]
        pose = env.sim.data.qpos
        xz_error = ((pose[:, [0, 2]] - reference[:, [0, 2]]) / 0.11).square().sum(dim=1)
        joint_error = (
            ((pose[:, self.joints] - reference[:, self.joints]) / 0.40)
            .square()
            .mean(dim=1)
        )
        orientation = (pose[:, 3:7] * reference[:, 3:7]).sum(dim=1).abs().clamp(max=1.0)
        tracking = torch.exp(
            -xz_error - 0.45 * joint_error - 10.0 * (1.0 - orientation)
        )
        return tracking * (command.started_at >= 0.0) * (command.phase < 1.55)


def add_stairs(spec: mujoco.MjSpec, depth: float, height: float = STEP_HEIGHT) -> None:
    """Two vertical risers with exposed tread surfaces, at x=0 and x=depth."""
    for name, left, right, top, color in (
        ("step_lower", 0.0, depth, height, (0.53, 0.60, 0.49, 1.0)),
        ("step", depth, 3.8, 2.0 * height, (0.34, 0.49, 0.55, 1.0)),
    ):
        bottom = -0.12
        spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=((left + right) / 2, 0.0, (top + bottom) / 2),
            size=((right - left) / 2, 0.86, (top - bottom) / 2),
            friction=(0.95, 0.005, 0.0001),
            rgba=color,
            margin=0.001,
        )


def stair_height(x: torch.Tensor, depth: float) -> torch.Tensor:
    return STAND_Z + STEP_HEIGHT * (
        smoothstep((x + 0.07) / 0.25) + smoothstep((x - depth + 0.06) / 0.28)
    )


def stair_observation(env: ManagerBasedRlEnv, depth: float) -> torch.Tensor:
    robot = env.scene["robot"].data
    x, y, z = robot.root_link_pos_w.unbind(-1)
    return torch.stack(
        (
            x.clamp(-1.5, 1.5),
            y,
            robot.heading_w,
            (z - STAND_Z) * 4.0,
            (stair_height(x, depth) - STAND_Z) * 4.0,
        ),
        dim=-1,
    )


def stair_height_reward(env: ManagerBasedRlEnv, depth: float) -> torch.Tensor:
    x, _, z = env.scene["robot"].data.root_link_pos_w.unbind(-1)
    return torch.exp(-((z - stair_height(x, depth)) / 0.075).square())


def stair_wheel_progress(
    env: ManagerBasedRlEnv, depth: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    wheels = env.scene["robot"].data.geom_pos_w[:, asset_cfg.geom_ids]
    x, _, z = wheels.amin(dim=1).unbind(-1)
    raised = ((z - 0.087) / STEP_HEIGHT).clamp(0.0, 2.0)
    approach = smoothstep((x + 0.32) / 0.22)
    across = smoothstep((x - depth + 0.1) / 0.50)
    return 0.70 * approach * raised / 2.0 + 0.30 * across


def body_on_lower_tread(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (env.scene["body_on_lower_step"].data.found > 0).any(dim=1)


def above_top_cost(env: ManagerBasedRlEnv, depth: float) -> torch.Tensor:
    robot = env.scene["robot"].data
    x, _, z = robot.root_link_pos_w.unbind(-1)
    tilt = robot.projected_gravity_b[:, :2].square().sum(dim=1)
    rotation = robot.root_link_ang_vel_b[:, :2].clamp(-6.0, 6.0).square().sum(dim=1)
    h = ((z - STAND_Z - 2.0 * STEP_HEIGHT) / 0.14).clamp(-2.0, 2.0)
    return smoothstep((x - depth - 0.18) / 0.36) * (
        1.8 * tilt + 0.08 * rotation + 0.16 * h.square()
    )


def make_stairs_env(
    num_envs: int,
    reference: Path,
    depth: float = TREAD_DEPTH,
    *,
    baseline: bool = False,
    evaluation: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_env(
        "step", STEP_HEIGHT, num_envs, evaluation=evaluation, hop_reference=reference
    )
    cfg.scene.spec_fn = partial(add_stairs, depth=depth)
    cfg.episode_length_s = 8.0
    cfg.commands["twist"].resampling_time_range = (12.0, 12.0)
    cfg.scene.sensors += (
        ContactSensorCfg(
            name="wheel_on_lower_step",
            primary=ContactMatch(mode="geom", pattern=D1H_WHEEL_GEOMS, entity="robot"),
            secondary=ContactMatch(mode="geom", pattern="step_lower"),
            fields=("found",),
            reduce="mindist",
        ),
        ContactSensorCfg(
            name="body_on_lower_step",
            primary=ContactMatch(
                mode="geom",
                pattern=r".*_collision(_\d+)?",
                entity="robot",
                exclude=(D1H_WHEEL_GEOMS,),
            ),
            secondary=ContactMatch(mode="geom", pattern="step_lower"),
            fields=("found",),
            reduce="mindist",
        ),
    )

    command = cfg.commands["twist"]
    if baseline:
        command.touchdown_sensor = "wheel_on_lower_step"
    else:
        command.touchdown_front_x = max(command.touchdown_front_x, depth + 0.065)
        command.touchdown_center_z = 2 * STEP_HEIGHT + 0.065
        for group in cfg.observations.values():
            group.terms["course"] = ObservationTermCfg(
                func=stair_observation, params={"depth": depth}
            )
        cfg.rewards["height"] = RewardTermCfg(
            func=stair_height_reward, weight=1.45, params={"depth": depth}
        )
        cfg.rewards["wheel_progress"] = RewardTermCfg(
            func=stair_wheel_progress,
            weight=4.0,
            params={
                "depth": depth,
                "asset_cfg": SceneEntityCfg("robot", geom_names=D1H_WHEEL_GEOMS),
            },
        )
        cfg.rewards["wheel_support"].weight = 1.25
        cfg.rewards["step_body_contact"].weight = -7.0
        cfg.rewards["lower_body_contact"] = RewardTermCfg(
            func=body_on_lower_tread, weight=-6.0
        )
        cfg.rewards["landing_stability"] = RewardTermCfg(
            func=above_top_cost, weight=-2.5, params={"depth": depth}
        )
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth", type=float, default=TREAD_DEPTH)
    parser.add_argument("--practice-states", type=Path)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--num-envs", type=int, default=768)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    torch.set_num_threads(2)
    env = make_stairs_env(args.num_envs, args.reference, args.depth)
    if args.practice_states is not None:
        practice_file = str(args.practice_states.resolve())
        env.events["stair_practice"] = EventTermCfg(
            func=StairPracticeReset,
            mode="reset",
            params={"path": practice_file},
        )
        with np.load(practice_file) as practice:
            if "tracking" in practice:
                env.rewards["stair_reference"] = RewardTermCfg(
                    func=StairReferenceReward,
                    weight=5.0,
                    params={"path": practice_file},
                )
    agent = make_agent(args.iterations)
    agent.experiment_name = "d1h_two_stairs"

    class TransferRunner(MjlabOnPolicyRunner):
        def __init__(self, env, train_cfg, log_dir, device):
            super().__init__(env, train_cfg, log_dir, device)
            self.load(
                str(args.init_checkpoint.resolve()),
                map_location=device,
                load_cfg={"actor": True, "critic": True},
            )
            with torch.no_grad():
                self.alg.get_policy().distribution.std_param.clamp_(min=0.25)

    task = "D1H-Two-High-Steps"
    register_mjlab_task(
        task, env, make_stairs_env(1, args.reference, args.depth), agent, TransferRunner
    )
    args.output.mkdir(parents=True, exist_ok=True)
    run_train(task, TrainConfig(env=env, agent=agent), args.output.resolve())


if __name__ == "__main__":
    main()
