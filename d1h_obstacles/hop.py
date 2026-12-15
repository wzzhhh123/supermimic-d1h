"""Reference control terms for the 10 cm D1H step."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.asset_zoo.robots.direct_drive_d1h.d1h_constants import D1H_WHEEL_GEOMS

from d1h_walk_turn.train import TurnCommand, TurnCommandCfg, WheelAction, WheelActionCfg


@dataclass(kw_only=True)
class HopCommandCfg(TurnCommandCfg):
    start_x: float
    times: tuple[float, ...]
    targets: tuple[tuple[float, float, float], ...]
    wheel_cap: float | None = None
    brake_gain: float = 0.0
    brake_margin: float = 0.18
    touchdown_blend_s: float = 0.30
    touchdown_blend_delay_s: float = 0.0
    brake_after_touchdown_only: bool = False
    touchdown_sensor: str = "wheel_on_step"
    touchdown_front_x: float = 0.07
    touchdown_center_z: float = 0.16
    leg_residual: float = 0.38
    wheel_residual: float = 0.40
    guide_heading_gain: float = 0.0

    def build(self, env: ManagerBasedRlEnv) -> HopCommand:
        return HopCommand(self, env)


class HopCommand(TurnCommand):
    cfg: HopCommandCfg

    def __init__(self, cfg: HopCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.started_at = torch.full((env.num_envs,), -1.0, device=self.device)
        self.practice_phase = torch.zeros_like(self.started_at)
        self.phase = torch.zeros_like(self.started_at)
        self.times = torch.tensor(cfg.times, device=self.device)
        self.samples = torch.tensor(cfg.targets, device=self.device)
        self.targets = torch.zeros((env.num_envs, 3), device=self.device)
        self.blend = torch.zeros((env.num_envs, 1), device=self.device)
        self.touchdown_at = torch.full_like(self.started_at, -1.0)
        self.landing_brake = torch.zeros_like(self.blend)
        self.wheel_ids, _ = self.robot.find_geoms(D1H_WHEEL_GEOMS)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        self.started_at[env_ids] = torch.where(
            self.practice_phase[env_ids] > 0.0, 0.0, -1.0
        )
        self.touchdown_at[env_ids] = -1.0

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        super()._update_command(env_ids)
        now = self._env.episode_length_buf * self._env.step_dt
        x = self.robot.data.root_link_pos_w[:, 0]
        trigger = (self.started_at < 0.0) & (x >= self.cfg.start_x)
        self.started_at.copy_(torch.where(trigger, now, self.started_at))
        phase = (now - self.started_at).clamp_min(0.0) + self.practice_phase
        self.phase.copy_(phase)
        end = self.times[-1]
        t = torch.minimum(phase, end)
        i = torch.searchsorted(self.times, t, right=True).clamp(
            1, self.times.numel() - 1
        )
        weight = (t - self.times[i - 1]) / (self.times[i] - self.times[i - 1])
        self.targets.copy_(
            torch.lerp(self.samples[i - 1], self.samples[i], weight[:, None])
        )
        blend = ((end + 0.16 - phase) / 0.16).clamp(0.0, 1.0)
        blend *= self.started_at >= 0.0
        if self.cfg.wheel_cap is not None:
            wheel_xz = self.robot.data.geom_pos_w[:, self.wheel_ids, :]
            above_platform = (
                (wheel_xz[..., 0] > self.cfg.touchdown_front_x)
                & (wheel_xz[..., 2] > self.cfg.touchdown_center_z)
            ).all(dim=1)
            supported = (self._env.scene[self.cfg.touchdown_sensor].data.found > 0).all(
                dim=1
            )
            touchdown = above_platform & supported & (self.started_at >= 0.0)
            self.touchdown_at.copy_(
                torch.where(
                    touchdown & (self.touchdown_at < 0.0), now, self.touchdown_at
                )
            )
            ease = (
                (now - self.touchdown_at - self.cfg.touchdown_blend_delay_s)
                / self.cfg.touchdown_blend_s
            ).clamp(0.0, 1.0)
            landed = self.touchdown_at >= 0.0
            self.landing_brake[:, 0] = ((now - self.touchdown_at) / 0.16).clamp(
                0.0, 1.0
            ) * landed
            ease = ease.square() * (3.0 - 2.0 * ease)
            blend *= torch.where(landed, 1.0 - ease, 1.0)
        self.blend[:, 0] = blend


@dataclass(kw_only=True)
class HopLegActionCfg(JointPositionActionCfg):
    def build(self, env: ManagerBasedRlEnv) -> HopLegAction:
        return HopLegAction(self, env)


class HopLegAction(JointPositionAction):
    def __init__(self, cfg: HopLegActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        by_joint = {"hip": 2, "thigh": 0, "calf": 1}
        self.reference_indices = [
            by_joint[name.split("_")[1]] for name in self.target_names
        ]
        self.ref_buffer = torch.zeros((env.num_envs, 3), device=self.device)

    def apply_actions(self) -> None:
        cmd = self._env.command_manager.get_term("twist")
        self.ref_buffer[:, :2] = cmd.targets[:, :2]
        nominal_pose = self.ref_buffer[:, self.reference_indices]
        normal = self._processed_actions
        guided = nominal_pose + cmd.cfg.leg_residual * (normal - self._offset)
        target = torch.lerp(normal, guided, cmd.blend)
        target -= self._entity.data.encoder_bias[:, self.target_ids]
        self._entity.set_joint_position_target(target, joint_ids=self.target_ids)


@dataclass(kw_only=True)
class HopWheelActionCfg(WheelActionCfg):
    def build(self, env: ManagerBasedRlEnv) -> HopWheelAction:
        return HopWheelAction(self, env)


class HopWheelAction(WheelAction):
    def apply_actions(self) -> None:
        cmd = self._env.command_manager.get_term("twist")
        forward, yaw = cmd.command[:, 0:1], cmd.command[:, 2:3]
        nominal = (forward - yaw * self.offset_y) / self.radius
        normal = nominal + self._processed_actions
        guided = cmd.targets[:, 2:3] + cmd.cfg.wheel_residual * self._processed_actions
        if cmd.cfg.guide_heading_gain:
            heading = self._entity.data.heading_w[:, None]
            yaw_rate = self._entity.data.root_link_ang_vel_w[:, 2:3]
            steering = cmd.cfg.guide_heading_gain * (heading + 0.16 * yaw_rate)
            guided = guided + (steering * self.offset_y / self.radius).clamp(-4.0, 4.0)
        if cmd.cfg.wheel_cap is not None:
            vx = self._entity.data.root_link_lin_vel_w[:, :1]
            overspeed = (vx - forward - cmd.cfg.brake_margin).clamp_min(0.0)
            brake = cmd.cfg.brake_gain * overspeed
            if cmd.cfg.brake_after_touchdown_only:
                normal = normal - cmd.landing_brake * brake
                guided = torch.lerp(
                    guided,
                    guided.clamp(max=cmd.cfg.wheel_cap) - brake,
                    cmd.landing_brake,
                )
            else:
                after_touchdown = (cmd.touchdown_at >= 0.0).unsqueeze(1)
                normal = normal - after_touchdown * brake
                guided = guided.clamp(max=cmd.cfg.wheel_cap) - brake
        target = torch.lerp(normal, guided, cmd.blend).clamp(-36.0, 36.0)
        self._entity.set_joint_velocity_target(target, joint_ids=self.target_ids)
