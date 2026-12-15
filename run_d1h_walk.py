"""
在 macOS MuJoCo 中运行本末科技 D1H 官方预训练策略 (flat.onnx)，让 D1H 自己站立和行走！

运行方式：
  /Users/wzh/.gemini/antigravity/scratch/mujoco_demo/.venv/bin/mjpython /Users/wzh/Desktop/supermimic玩/run_d1h_walk.py

键盘控制（点击 3D 窗口获得焦点后按键）：
  - W / S : 前进 / 后退（增减线速度）
  - A / D : 左转 / 右转（增减角速度）
  - R     : 速度清零（原地平衡站立）
  - Backspace : 重置机器人姿态
"""
import time
import numpy as np
import mujoco
import mujoco.viewer
import onnxruntime as ort

SCENE_XML = "/Users/wzh/Desktop/supermimic玩/ddt_ros2_control/urdfs/d1h_description/mujoco/scene.xml"
ONNX_PATH = "/Users/wzh/Desktop/supermimic玩/ddt_ros2_control/controller/rl_controller/config/d1h/flat.onnx"

# 来自官方 config/d1h/controllers.yaml
NUM_OBS = 33
NUM_ACTIONS = 8
HISTORY_LEN = 10
WHEEL_INDICES = [3, 7]

DEFAULT_JPOS = np.array([0.0, 0.8, -1.5, 0.0, 0.0, 0.8, -1.5, 0.0], dtype=np.float32)
JOINT_KP = np.array([40.0, 40.0, 40.0, 10.0, 40.0, 40.0, 40.0, 10.0], dtype=np.float32)
JOINT_KD = np.array([1.2, 1.2, 1.2, 0.6, 1.2, 1.2, 1.2, 0.6], dtype=np.float32)
ACTION_SCALES = np.array([0.25, 0.5, 0.5, 0.5, 0.25, 0.5, 0.5, 0.5], dtype=np.float32)
TORQUE_LIMIT = np.array([80.0, 80.0, 80.0, 20.0, 80.0, 80.0, 80.0, 20.0], dtype=np.float32)

CMD_SCALE = np.array([2.0, 2.0, 0.25], dtype=np.float32)
ANG_VEL_SCALE = 0.25
DOF_POS_SCALE = 1.0
DOF_VEL_SCALE = 0.05
POLICY_DT = 0.01  # 100 Hz


class D1HController:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data
        self.session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
        self.base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")

        # 默认先给一个温和的前进速度，打开窗口就能看到它站稳往前走
        self.cmd = np.array([0.35, 0.0, 0.0], dtype=np.float32)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        # 设置初始高度与默认站姿关节角
        self.data.qpos[2] = 0.45
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[7:7 + NUM_ACTIONS] = DEFAULT_JPOS
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.ang_vel_filt = np.zeros(3, dtype=np.float32)
        self.last_action = np.zeros(NUM_ACTIONS, dtype=np.float32)
        self.action = np.zeros(NUM_ACTIONS, dtype=np.float32)

        obs0 = self.compute_obs()
        self.obs_history = np.tile(obs0, (HISTORY_LEN, 1)).astype(np.float32)

    def compute_obs(self) -> np.ndarray:
        # 机体角速度（局部坐标系）
        gyro = self.data.qvel[3:6].astype(np.float32)
        self.ang_vel_filt = 0.97 * gyro + 0.03 * self.ang_vel_filt

        # 机体坐标系下的重力投影
        r_world_from_body = self.data.xmat[self.base_id].reshape(3, 3)
        gravity_body = (r_world_from_body.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)

        # 关节位置与速度（轮子位置清零）
        q = self.data.qpos[7:7 + NUM_ACTIONS].astype(np.float32).copy()
        dq = self.data.qvel[6:6 + NUM_ACTIONS].astype(np.float32).copy()
        for idx in WHEEL_INDICES:
            q[idx] = 0.0

        obs = np.concatenate([
            self.ang_vel_filt * ANG_VEL_SCALE,
            gravity_body,
            self.cmd * CMD_SCALE,
            (q - DEFAULT_JPOS) * DOF_POS_SCALE,
            dq * DOF_VEL_SCALE,
            self.last_action,
        ]).astype(np.float32)
        return obs

    def step_policy(self):
        obs = self.compute_obs()
        outputs = self.session.run(
            ["nn_output"],
            {
                "nn_input0": obs.reshape(1, NUM_OBS),
                "nn_input1": self.obs_history.reshape(1, HISTORY_LEN, NUM_OBS),
            },
        )
        self.action = outputs[0][0].astype(np.float32)
        self.last_action = self.action.copy()

        # 更新历史队列（最旧的丢弃，最新的放末尾）
        self.obs_history[:-1] = self.obs_history[1:]
        self.obs_history[-1] = obs

    def compute_torque(self) -> np.ndarray:
        q = self.data.qpos[7:7 + NUM_ACTIONS].astype(np.float32)
        dq = self.data.qvel[6:6 + NUM_ACTIONS].astype(np.float32)
        tau = np.zeros(NUM_ACTIONS, dtype=np.float32)

        for i in range(NUM_ACTIONS):
            action_scaled = self.action[i] * ACTION_SCALES[i]
            cmd_pos = action_scaled + DEFAULT_JPOS[i]
            if i in WHEEL_INDICES:
                tau[i] = JOINT_KP[i] * cmd_pos - JOINT_KD[i] * dq[i]
            else:
                tau[i] = JOINT_KP[i] * (cmd_pos - q[i]) - JOINT_KD[i] * dq[i]

        return np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)


def main():
    model = mujoco.MjModel.from_xml_path(SCENE_XML)
    data = mujoco.MjData(model)
    ctrl = D1HController(model, data)

    decimation = max(1, int(round(POLICY_DT / model.opt.timestep)))
    pending_reset = [False]

    def key_callback(keycode):
        # 方向键（不触发中文输入法！）：Up=265, Down=264, Left=263, Right=262
        ch = chr(keycode).upper() if 32 <= keycode < 127 else ""
        if keycode == 265 or ch == "W":
            ctrl.cmd[0] = np.clip(ctrl.cmd[0] + 0.2, -0.5, 1.0)
        elif keycode == 264 or ch == "S":
            ctrl.cmd[0] = np.clip(ctrl.cmd[0] - 0.2, -0.5, 1.0)
        elif keycode == 263 or ch == "A":
            ctrl.cmd[2] = np.clip(ctrl.cmd[2] + 0.3, -1.0, 1.0)
        elif keycode == 262 or ch == "D":
            ctrl.cmd[2] = np.clip(ctrl.cmd[2] - 0.3, -1.0, 1.0)
        elif keycode == 257 or ch == "R":  # Enter 或 R：原地站稳
            ctrl.cmd[:] = 0.0
        elif keycode == 259:  # Backspace：线程安全地标记重置
            pending_reset[0] = True
            print("已触发重置，机器人回到起点")
            return
        else:
            return
        print(f"当前速度指令 -> 前进 vx={ctrl.cmd[0]:.2f} m/s, 转向 wz={ctrl.cmd[2]:.2f} rad/s")

    print("=== 本末 D1H 官方 flat.onnx 策略仿真 ===")
    print("默认前进速度 vx=0.35 m/s，打开后即可看到 D1H 自己平衡并向前走！")
    print("推荐用方向键控制（不受中文输入法影响）：↑/↓ 调前后速度 | ←/→ 调左右转向 | Enter 原地站稳 | Backspace 重置")

    step_count = 0
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        while viewer.is_running():
            t0 = time.time()
            with viewer.lock():
                if pending_reset[0]:
                    ctrl.reset()
                    pending_reset[0] = False
                    step_count = 0
                if step_count % decimation == 0:
                    ctrl.step_policy()
                data.ctrl[:] = ctrl.compute_torque()
                mujoco.mj_step(model, data)
            step_count += 1

            if step_count % decimation == 0:
                viewer.sync()

            dt = model.opt.timestep - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
