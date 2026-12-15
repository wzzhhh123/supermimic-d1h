"""Train D1H low-speed step climbing and moving crouch policies."""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import mujoco
import torch
from mjlab.asset_zoo.robots.direct_drive_d1h.d1h_constants import D1H_WHEEL_GEOMS
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers import (
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.scripts.train import TrainConfig, run_train
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import register_mjlab_task

from d1h_obstacles.hop import HopCommandCfg, HopLegActionCfg, HopWheelActionCfg
from d1h_walk_turn.train import (
    LEG_JOINTS,
    WHEEL_JOINTS,
    TurnCommandCfg,
    make_agent,
    make_env as make_base_env,
)

DEFAULT_SIZE = {"step": 0.025, "bar": 0.46}
STAND_Z = 0.45624
CROUCH_Z = 0.335
EXIT_X = 0.74
BAR_HALF_DEPTH = 0.07
STEP_X = 0.0
SPEEDS = (0.32, 0.48)


def position(env: ManagerBasedRlEnv) -> torch.Tensor:
    return env.scene["robot"].data.root_link_pos_w


def smoothstep(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return x.square() * (3.0 - 2.0 * x)


def crouch_fraction(x: torch.Tensor) -> torch.Tensor:
    return smoothstep((x + 0.75) / 0.38) * smoothstep((0.72 - x) / 0.36)


def target_height(x: torch.Tensor, task: str, size: float) -> torch.Tensor:
    if task == "step":
        return STAND_Z + size * smoothstep((x + 0.07) / 0.25)
    return STAND_Z + (CROUCH_Z - STAND_Z) * crouch_fraction(x)


def course_observation(env: ManagerBasedRlEnv, task: str, size: float) -> torch.Tensor:
    x, y, z = position(env).unbind(-1)
    heading = env.scene["robot"].data.heading_w
    height = target_height(x, task, size)
    return torch.stack(
        (x.clamp(-1.5, 1.5), y, heading, (z - STAND_Z) * 4.0, (height - STAND_Z) * 4.0),
        dim=-1,
    )


@dataclass(kw_only=True)
class CrouchActionCfg(JointPositionActionCfg):
    def build(self, env: ManagerBasedRlEnv) -> CrouchAction:
        return CrouchAction(self, env)


class CrouchAction(JointPositionAction):
    """Add learned joint corrections to a symmetric D1H crouch reference."""

    def __init__(self, cfg: CrouchActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        # Standing and 0.335 m crouching endpoints from wheel-ground sagittal IK.
        offsets = {"hip": 0.0, "thigh": 0.341748, "calf": -0.623018}
        self.crouch_offset = torch.tensor(
            [offsets[name.split("_")[1]] for name in self.target_names],
            device=self.device,
        )

    def apply_actions(self) -> None:
        fraction = crouch_fraction(position(self._env)[:, 0:1])
        target = self._processed_actions + fraction * self.crouch_offset
        target -= self._entity.data.encoder_bias[:, self.target_ids]
        self._entity.set_joint_position_target(target, joint_ids=self.target_ids)


def speed_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"].data
    command = env.command_manager.get_command("twist")[:, 0]
    vx, vy, _ = robot.root_link_lin_vel_w.unbind(-1)
    return torch.exp(-((command - vx).square() + vy.square()) / 0.24**2)


def route_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"].data
    return torch.exp(
        -((position(env)[:, 1] / 0.20).square() + robot.heading_w.square())
    )


def height_reward(env: ManagerBasedRlEnv, task: str, size: float) -> torch.Tensor:
    x, _, z = position(env).unbind(-1)
    return torch.exp(-((z - target_height(x, task, size)) / 0.065).square())


def progress_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
    return smoothstep((position(env)[:, 0] + 0.40) / 1.14)


def left_course(env: ManagerBasedRlEnv) -> torch.Tensor:
    return position(env)[:, 1].abs() > 0.42


def bar_contact(env: ManagerBasedRlEnv) -> torch.Tensor:
    contact = env.scene["bar_contact"].data
    current = (contact.found > 0).any(dim=1)
    return current | (contact.force_history.norm(dim=-1) > 0.1).any(dim=(1, 2))


def both_wheels_on_step(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (env.scene["wheel_on_step"].data.found > 0).all(dim=1)


def high_step_wheel_progress(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    size: float,
) -> torch.Tensor:
    wheels = env.scene["robot"].data.geom_pos_w[:, asset_cfg.geom_ids]
    x, _, z = wheels.amin(dim=1).unbind(dim=-1)
    raised = ((z - 0.087) / size).clamp(0.0, 1.1)
    near_edge = smoothstep((x + 0.29) / 0.16)
    across = smoothstep((x + 0.11) / 0.40)
    return 0.6 * near_edge * raised + 0.4 * across


def step_body_contact(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (env.scene["step_body_contact"].data.found > 0).any(dim=1)


def hop_overspeed_cost(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"].data
    command = env.command_manager.get_command("twist")[:, 0]
    excess = (robot.root_link_lin_vel_w[:, 0] - command - 0.11).clamp(0.0, 2.0)
    return excess.square()


def landing_stability_cost(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"].data
    x, _, z = robot.root_link_pos_w.unbind(dim=-1)
    active = smoothstep((x - 0.11) / 0.36)
    roll_pitch = robot.projected_gravity_b[:, :2].square().sum(dim=-1)
    rotation = robot.root_link_ang_vel_b[:, :2].clamp(-6.0, 6.0).square().sum(dim=-1)
    height_error = ((z - (STAND_Z + 0.10)) / 0.14).clamp(-2.0, 2.0)
    return active * (1.8 * roll_pitch + 0.08 * rotation + 0.16 * height_error.square())


def reset_high_step_practice(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
) -> None:
    """Give some training worlds extra practice at the edge and with one wheel up."""
    robot = env.scene["robot"]
    draw = torch.rand(len(env_ids), device=env.device)
    near_ids = env_ids[(draw >= 0.17) & (draw < 0.39)]
    one_wheel_ids = env_ids[draw < 0.17]

    near_pose = torch.zeros((len(near_ids), 7), device=env.device)
    near_pose[:, 0] = torch.rand(len(near_ids), device=env.device) * 0.08 - 0.31
    near_pose[:, 2] = STAND_Z + 0.004
    near_pose[:, 3] = 1.0
    robot.write_root_link_pose_to_sim(near_pose, env_ids=near_ids)

    # Symmetric 10 cm support poses from sagittal IK. Yaw advances the raised
    # wheel onto the platform while leaving the opposite wheel on the floor.
    n = len(one_wheel_ids)
    left_up = torch.rand(n, device=env.device) < 0.5
    half_yaw = torch.where(left_up, -0.23, 0.23)
    pose = torch.zeros((n, 7), device=env.device)
    pose[:, 0] = torch.rand(n, device=env.device) * 0.02 - 0.026
    pose[:, 2] = 0.501
    pose[:, 3] = half_yaw.cos()
    pose[:, 6] = half_yaw.sin()
    up = torch.tensor((0.973870, -1.824065), device=env.device)
    down = torch.tensor((0.663121, -1.238571), device=env.device)
    joints = torch.cat(
        (
            torch.where(left_up[:, None], up, down),
            torch.where(left_up[:, None], down, up),
        ),
        dim=1,
    )
    robot.write_root_link_pose_to_sim(pose, env_ids=one_wheel_ids)
    robot.write_joint_state_to_sim(
        joints,
        torch.zeros_like(joints),
        joint_ids=asset_cfg.joint_ids,
        env_ids=one_wheel_ids,
    )


def add_course(spec: mujoco.MjSpec, task: str, size: float) -> None:
    world = spec.worldbody
    if task == "step":
        world.add_geom(
            name="step",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=(STEP_X + 1.5, 0.0, -0.06 + size / 2.0),
            size=(1.5, 0.86, 0.06 + size / 2.0),
            friction=(0.95, 0.005, 0.0001),
            rgba=(0.39, 0.52, 0.52, 1.0),
            margin=0.001,
        )
    else:
        world.add_geom(
            name="bar",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=(0.0, 0.0, size + 0.025),
            size=(BAR_HALF_DEPTH, 0.74, 0.025),
            rgba=(0.89, 0.52, 0.14, 1.0),
            margin=0.001,
        )
        for sign in (-1, 1):
            world.add_geom(
                name=f"stand_{sign}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=(0.0, sign * 0.73, size / 2.0),
                size=(0.026, 0.026, size / 2.0),
                rgba=(0.39, 0.45, 0.49, 1.0),
                contype=0,
                conaffinity=0,
            )


def make_env(
    task: str,
    size: float,
    num_envs: int,
    speed: tuple[float, float] = SPEEDS,
    evaluation: bool = False,
    lift_practice: bool = False,
    hop_reference: Path | None = None,
) -> ManagerBasedRlEnvCfg:
    cfg = make_base_env("nearby", num_envs)
    cfg.scene.env_spacing = (
        0.0  # All independent Warp worlds use the same obstacle frame.
    )
    cfg.scene.spec_fn = partial(add_course, task=task, size=size)
    cfg.scene.entities["robot"].articulation.actuators[-1].damping = 2.7
    cfg.episode_length_s = 6.8
    cfg.auto_reset = not evaluation
    cfg.viewer.distance = 2.6

    command_args = dict(
        entity_name="robot",
        resampling_time_range=(9.0, 9.0),
        mirror=False,
        ranges=TurnCommandCfg.Ranges(speed, (0.0, 0.0), (0.0, 0.0)),
    )
    if hop_reference is None:
        cfg.commands["twist"] = TurnCommandCfg(**command_args)
    else:
        reference = json.loads(hop_reference.read_text())
        cfg.commands["twist"] = HopCommandCfg(
            **command_args,
            start_x=reference["start_x"],
            times=tuple(reference["times"]),
            targets=tuple(tuple(sample) for sample in reference["targets"]),
            **reference.get("speed_control", {}),
        )
        cfg.actions["legs"] = HopLegActionCfg(
            entity_name="robot",
            actuator_names=(LEG_JOINTS,),
            scale=0.24,
        )
        cfg.actions["wheels"] = HopWheelActionCfg(
            entity_name="robot",
            actuator_names=(WHEEL_JOINTS,),
            scale=4.0,
            use_default_offset=False,
        )
    for group in cfg.observations.values():
        group.terms["course"] = ObservationTermCfg(
            func=course_observation, params={"task": task, "size": size}
        )
        group.enable_corruption = False

    reset = cfg.events["reset_base"].params["pose_range"]
    reset.update(x=(-1.24, -0.88), y=(-0.045, 0.045), yaw=(-0.08, 0.08))
    reset["pitch"] = (-0.04, 0.04)
    cfg.actions["wheels"].scale = 4.0
    cfg.rewards.pop("leg_posture")
    cfg.rewards["track_linear_velocity"] = RewardTermCfg(func=speed_reward, weight=3.1)
    cfg.rewards["track_angular_velocity"].weight = 0.28
    cfg.rewards["route"] = RewardTermCfg(func=route_reward, weight=0.85)
    cfg.rewards["height"] = RewardTermCfg(
        func=height_reward, weight=1.2, params={"task": task, "size": size}
    )
    cfg.rewards["progress"] = RewardTermCfg(func=progress_reward, weight=1.1)
    cfg.rewards["upright"].weight = 0.85
    cfg.rewards["fall_penalty"] = RewardTermCfg(func=mdp.is_terminated, weight=-12.0)
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(48.0)
    cfg.terminations["left_course"] = TerminationTermCfg(func=left_course)
    if task == "step":
        cfg.scene.sensors = (
            ContactSensorCfg(
                name="wheel_on_step",
                primary=ContactMatch(
                    mode="geom",
                    pattern=D1H_WHEEL_GEOMS,
                    entity="robot",
                ),
                secondary=ContactMatch(mode="geom", pattern="step"),
                fields=("found",),
                reduce="mindist",
            ),
        )
        cfg.rewards["wheel_support"] = RewardTermCfg(
            func=both_wheels_on_step, weight=0.35
        )
        if size >= 0.085:
            cfg.rewards["wheel_progress"] = RewardTermCfg(
                func=high_step_wheel_progress,
                weight=3.0,
                params={
                    "asset_cfg": SceneEntityCfg("robot", geom_names=D1H_WHEEL_GEOMS),
                    "size": size,
                },
            )
        if lift_practice or hop_reference is not None:
            cfg.scene.sensors += (
                ContactSensorCfg(
                    name="step_body_contact",
                    primary=ContactMatch(
                        mode="geom",
                        pattern=r".*_collision(_\d+)?",
                        entity="robot",
                        exclude=(D1H_WHEEL_GEOMS,),
                    ),
                    secondary=ContactMatch(mode="geom", pattern="step"),
                    fields=("found",),
                    reduce="mindist",
                ),
            )
            cfg.rewards["step_body_contact"] = RewardTermCfg(
                func=step_body_contact, weight=-10.0
            )
            cfg.rewards["wheel_support"].weight = 1.0
        if hop_reference is not None and "speed_control" in reference:
            cfg.rewards["track_linear_velocity"].weight = 4.5
            cfg.rewards["action_rate_l2"].weight = -0.075
            cfg.rewards["hop_overspeed"] = RewardTermCfg(
                func=hop_overspeed_cost, weight=-7.0
            )
            cfg.rewards["landing_stability"] = RewardTermCfg(
                func=landing_stability_cost, weight=-2.0
            )
        if lift_practice:
            cfg.events["step_lift_practice"] = EventTermCfg(
                func=reset_high_step_practice,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg(
                        "robot",
                        joint_names=(
                            "FL_thigh_joint",
                            "FL_calf_joint",
                            "FR_thigh_joint",
                            "FR_calf_joint",
                        ),
                        preserve_order=True,
                    )
                },
            )
    else:
        cfg.actions["legs"] = CrouchActionCfg(
            entity_name="robot", actuator_names=(LEG_JOINTS,), scale=0.16
        )
        cfg.scene.sensors = (
            ContactSensorCfg(
                name="bar_contact",
                primary=ContactMatch(mode="geom", pattern="bar"),
                secondary=ContactMatch(
                    mode="subtree", pattern="base_link", entity="robot"
                ),
                fields=("found", "force"),
                reduce="maxforce",
                history_length=cfg.decimation,
            ),
        )
        cfg.rewards["bar_contact"] = RewardTermCfg(func=bar_contact, weight=-9.0)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=DEFAULT_SIZE)
    parser.add_argument("--size", type=float)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--hop-reference", type=Path)
    parser.add_argument("--num-envs", type=int, default=768)
    parser.add_argument(
        "--lift-practice",
        action="store_true",
        help="Use partial mounting resets for the 10 cm step",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        help="Initialize actor and critic from a prior run",
    )
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0" if args.device == "cuda" else ""
    torch.set_num_threads(2)
    size = DEFAULT_SIZE[args.task] if args.size is None else args.size
    if args.lift_practice and (args.task != "step" or abs(size - 0.10) > 1e-6):
        parser.error("--lift-practice needs a 0.10 m step")
    if args.hop_reference is not None and (
        args.task != "step" or abs(size - 0.10) > 1e-6 or args.lift_practice
    ):
        parser.error("--hop-reference needs a 0.10 m step without --lift-practice")
    env = make_env(
        args.task,
        size,
        args.num_envs,
        lift_practice=args.lift_practice,
        hop_reference=args.hop_reference,
    )
    agent = make_agent(args.iterations)
    agent.experiment_name = f"d1h_{args.task}"
    task_id = f"D1H-Obstacle-{args.task}"
    runner_cls = None
    if args.init_checkpoint:
        checkpoint = args.init_checkpoint.resolve()
        if not checkpoint.is_file():
            parser.error(f"Checkpoint not found: {checkpoint}")

        class WarmStartRunner(MjlabOnPolicyRunner):
            def __init__(self, env, train_cfg, log_dir, device):
                super().__init__(env, train_cfg, log_dir, device)
                self.load(
                    str(checkpoint),
                    load_cfg={"actor": True, "critic": True},
                    map_location=device,
                )
                with torch.no_grad():
                    min_std = (
                        0.22
                        if args.hop_reference
                        and "speed_control"
                        in json.loads(args.hop_reference.read_text())
                        else 0.40
                    )
                    self.alg.get_policy().distribution.std_param.clamp_(min=min_std)
                print(f"Initialized actor and critic from {checkpoint}")

        runner_cls = WarmStartRunner
    register_mjlab_task(
        task_id,
        env,
        make_env(args.task, size, 1, hop_reference=args.hop_reference),
        agent,
        runner_cls,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    run_train(task_id, TrainConfig(env=env, agent=agent), args.output.resolve())


if __name__ == "__main__":
    main()
