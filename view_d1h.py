"""
在 macOS MuJoCo 中交互式查看本末科技 D1H 机器人模型

运行方式：
  /Users/wzh/.gemini/antigravity/scratch/mujoco_demo/.venv/bin/mjpython /Users/wzh/Desktop/supermimic玩/view_d1h.py
"""
import time
import mujoco
import mujoco.viewer

SCENE_XML = "/Users/wzh/Desktop/supermimic玩/ddt_ros2_control/urdfs/d1h_description/mujoco/scene.xml"


def main():
    model = mujoco.MjModel.from_xml_path(SCENE_XML)
    data = mujoco.MjData(model)

    print("本末 D1H 模型加载成功！")
    print(f"驱动关节数: {model.nu} | 自由度: {model.nv}")
    print("提示：")
    print("  - 右侧面板展开 Control 可以手动拖动 8 个关节滑块")
    print("  - 左键拖动旋转视角 | 右键拖动平移 | 滚轮缩放")
    print("  - 按空格键暂停/继续仿真，关闭窗口退出")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()
            dt = model.opt.timestep - (time.time() - step_start)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
