"""Train a D1H policy to track forward speed and signed yaw rate on flat ground."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from mjlab.actuator import BuiltinVelocityActuatorCfg
from mjlab.asset_zoo.robots.direct_drive_d1h.d1h_constants import (
    D1H_ROOT_BODY,
    D1H_WHEEL_GEOMS,
    get_d1h_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp
from mjlab.envs.mdp.actions import (
    JointPositionActionCfg,
    JointVelocityAction,
    JointVelocityActionCfg,
)
from mjlab.managers import RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scripts.train import TrainConfig, run_train
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains import TerrainEntityCfg

TASK_ID = "D1H-Walk-Turn"
# Forward m/s and absolute yaw rad/s. Both signs occur with equal probability.
PRESETS = {
    "fixed": ((1.0, 1.0), (3.0, 3.0)),
    "nearby": ((0.9, 1.1), (2.7, 3.3)),
    "wide": ((0.7, 1.3), (2.2, 3.8)),
}
LEG_JOINTS = r"F[LR]_(hip|thigh|calf)_joint"
WHEEL_JOINTS = r"F[LR]_foot_joint"


@dataclass(kw_only=True)
class TurnCommandCfg(UniformVelocityCommandCfg):
    mirror: bool = True

    def build(self, env: ManagerBasedRlEnv) -> TurnCommand:
        return TurnCommand(self, env)


class TurnCommand(UniformVelocityCommand):
    cfg: TurnCommandCfg

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if self.cfg.mirror:
            signs = torch.empty(len(env_ids), device=self.device).bernoulli_(0.5)
            self.vel_command_b[env_ids, 2] *= 2.0 * signs - 1.0


@dataclass(kw_only=True)
class WheelActionCfg(JointVelocityActionCfg):
    def build(self, env: ManagerBasedRlEnv) -> WheelAction:
        return WheelAction(self, env)


class WheelAction(JointVelocityAction):
    """Learn corrections to the differential-drive wheel speed targets."""

    def __init__(self, cfg: WheelActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        # Wheel radius and half the nominal track width, from the D1H MJCF.
        self.radius = 0.087
        self.offset_y = torch.tensor(
            [
                0.2245 if name.startswith("FL_") else -0.2245
                for name in self.target_names
            ],
            device=self.device,
        )

    def apply_actions(self) -> None:
        command = self._env.command_manager.get_command("twist")
        forward, yaw = command[:, 0:1], command[:, 2:3]
        nominal = (forward - yaw * self.offset_y) / self.radius
        target = (nominal + self._processed_actions).clamp(-36.0, 36.0)
        self._entity.set_joint_velocity_target(target, joint_ids=self.target_ids)


def yaw_tracking(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
    command = env.command_manager.get_command("twist")
    yaw = env.scene["robot"].data.root_link_ang_vel_w[:, 2]
    error = command[:, 2] - yaw
    return torch.exp(-error.square() / std**2)


def leg_posture_cost(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return mdp.joint_pos_rel(env, asset_cfg=asset_cfg).square().sum(dim=-1)


def make_env(
    preset: str,
    num_envs: int = 1,
    evaluation: tuple[float, float] | None = None,
) -> ManagerBasedRlEnvCfg:
    cfg = make_velocity_env_cfg()
    robot = get_d1h_robot_cfg()
    robot.articulation.actuators = (
        robot.articulation.actuators[0],
        BuiltinVelocityActuatorCfg(
            target_names_expr=(WHEEL_JOINTS,), damping=1.8, effort_limit=20.0
        ),
    )
    cfg.scene.entities = {"robot": robot}
    cfg.scene.terrain = TerrainEntityCfg(terrain_type="plane")
    cfg.scene.sensors = ()
    cfg.scene.num_envs = num_envs
    cfg.viewer.body_name = D1H_ROOT_BODY
    cfg.viewer.distance = 1.8
    cfg.episode_length_s = 9.0

    for group in cfg.observations.values():
        for name in (
            "height_scan",
            "foot_height",
            "foot_air_time",
            "foot_contact",
            "foot_contact_forces",
        ):
            group.terms.pop(name, None)
        group.terms["joint_pos"].params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=(LEG_JOINTS,)
        )
        group.terms["base_lin_vel"].scale = 1.0
        group.terms["base_ang_vel"].scale = 0.25
        group.terms["joint_vel"].scale = 0.08
        group.terms["command"].scale = (1.0, 1.0, 0.33)
        if evaluation is not None:
            group.enable_corruption = False

    cfg.actions = {
        "legs": JointPositionActionCfg(
            entity_name="robot", actuator_names=(LEG_JOINTS,), scale=0.24
        ),
        "wheels": WheelActionCfg(
            entity_name="robot",
            actuator_names=(WHEEL_JOINTS,),
            scale=6.0,
            use_default_offset=False,
        ),
    }
    forward, yaw = PRESETS[preset]
    if evaluation is not None:
        forward = (evaluation[0],) * 2
        yaw = (evaluation[1],) * 2
    cfg.commands = {
        "twist": TurnCommandCfg(
            entity_name="robot",
            resampling_time_range=(10.0, 10.0),
            mirror=evaluation is None,
            ranges=UniformVelocityCommandCfg.Ranges(forward, (0.0, 0.0), yaw),
        ),
    }

    cfg.events.pop("push_robot")
    cfg.events.pop("base_com")
    cfg.events.pop("encoder_bias")
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = D1H_WHEEL_GEOMS
    cfg.events["foot_friction"].params["ranges"] = (0.65, 1.1)
    cfg.events["reset_base"].params["pose_range"] = {
        "z": (0.0, 0.012),
        "pitch": (-0.06, 0.06),
        "roll": (-0.04, 0.04),
    }
    cfg.events["reset_robot_joints"].params["position_range"] = (-0.02, 0.02)
    if evaluation is not None:
        cfg.auto_reset = False

    cfg.rewards = {
        name: cfg.rewards[name]
        for name in (
            "track_linear_velocity",
            "upright",
            "dof_pos_limits",
            "action_rate_l2",
        )
    }
    cfg.rewards["track_linear_velocity"].weight = 3.0
    cfg.rewards["track_angular_velocity"] = RewardTermCfg(
        func=yaw_tracking, weight=3.0, params={"std": 1.2}
    )
    cfg.rewards["upright"].weight = 0.65
    cfg.rewards["upright"].params = {"std": 0.45}
    cfg.rewards["action_rate_l2"].weight = -0.045
    cfg.rewards["leg_posture"] = RewardTermCfg(
        func=leg_posture_cost,
        weight=-0.25,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(LEG_JOINTS,))},
    )
    cfg.terminations.pop("out_of_terrain_bounds")
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(55.0)
    cfg.terminations["low_base"] = TerminationTermCfg(
        func=mdp.root_height_below_minimum, params={"minimum_height": 0.24}
    )
    cfg.curriculum = {}
    return cfg


def make_agent(iterations: int = 500) -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        max_iterations=iterations,
        num_steps_per_env=24,
        save_interval=100,
        experiment_name="d1h_walk_turn",
        logger="tensorboard",
        clip_actions=3.0,
        upload_model=False,
        actor=RslRlModelCfg(
            hidden_dims=(128, 128),
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.55,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(hidden_dims=(128, 128), obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(
            num_learning_epochs=4,
            num_mini_batches=4,
            learning_rate=5e-4,
            entropy_coef=0.002,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", choices=PRESETS)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--num-envs", type=int, default=768)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0" if args.device == "cuda" else ""
    torch.set_num_threads(2)
    env = make_env(args.preset, args.num_envs)
    agent = make_agent(args.iterations)
    register_mjlab_task(TASK_ID, env, make_env(args.preset), agent)
    args.output.mkdir(parents=True, exist_ok=True)
    run_train(TASK_ID, TrainConfig(env=env, agent=agent), args.output.resolve())


if __name__ == "__main__":
    main()
