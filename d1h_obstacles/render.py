"""Render a saved obstruction-course rollout with its measured speeds."""

from __future__ import annotations

import argparse
import subprocess
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
from mjlab.scene import Scene
from PIL import Image, ImageDraw, ImageFont

from d1h_obstacles.stairs import add_stairs
from d1h_obstacles.train import DEFAULT_SIZE, make_env

WIDTH, HEIGHT = 1280, 720


def render(task: str, trace: Path, output: Path) -> None:
    with np.load(trace) as saved:
        record = dict(saved)
    size = float(record["obstacle_m"])
    speed = float(record["command_m_s"])
    fps = round(float(record["fps"]))
    success = bool(record["succeeded"])
    exit_time = float(record["exit_s"])
    step_depth = float(record.get("step_depth", 0.0))
    reference_only = bool(record.get("reference_only", False))

    scene_cfg = make_env(task, size, 1).scene
    if task == "step" and step_depth > 0.0:
        scene_cfg.spec_fn = partial(add_stairs, depth=step_depth, height=size)
    model = Scene(scene_cfg, "cpu").compile()
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    model.vis.quality.shadowsize = 2048
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = 112
    camera.elevation = -21 if task == "step" else -23
    camera.distance = 2.8 if task == "step" else 3.2
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    title = (
        f"Step  /  {100 * size:g} cm"
        if task == "step"
        else f"Bar clearance  /  {100 * size:g} cm"
    )
    if step_depth > 0.0:
        title = f"2 x {100 * size:g} cm steps  /  {100 * step_depth:g} cm tread"
    panel_width = 663 if step_depth > 0.0 else 525
    title_font = ImageFont.load_default(size=32)
    body_font = ImageFont.load_default(size=23)

    output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with (
        mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer,
        subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as encoder,
    ):
        assert encoder.stdin is not None
        with encoder.stdin as video:
            for frame, (qpos, vx) in enumerate(
                zip(record["qpos"], record["vx"], strict=True)
            ):
                data.qpos[:] = qpos
                mujoco.mj_forward(model, data)
                # Keep the obstacle in view throughout the approach and exit.
                camera.lookat[:] = (0.33 * float(qpos[0]), 0.0, 0.24)
                renderer.update_scene(data, camera=camera, scene_option=options)
                frame_image = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame_image)
                draw.rounded_rectangle(
                    (20, 20, panel_width, 147), radius=10, fill="#172126"
                )
                time = frame / fps
                draw.text(
                    (37, 31),
                    f"{title}   |   {time:04.1f} s",
                    font=title_font,
                    fill="#edf6f7",
                )
                draw.text(
                    (37, 83),
                    f"Reference replay   Measured  {vx:.2f} m/s"
                    if reference_only
                    else f"Target  {speed:.2f} m/s   Measured  {vx:.2f} m/s",
                    font=body_font,
                    fill="#8ce0d0",
                )
                draw.text(
                    (37, 114),
                    f"Base height   {100 * qpos[2]:.1f} cm",
                    font=body_font,
                    fill="#c7d5db",
                )
                if success and time >= exit_time:
                    draw.rounded_rectangle(
                        (20, 158, 249, 197), radius=7, fill="#172126"
                    )
                    draw.text(
                        (37, 164), "Crossing complete", font=body_font, fill="#8ce0d0"
                    )
                elif not success and frame == len(record["qpos"]) - 1:
                    draw.rounded_rectangle(
                        (20, 158, 249, 197), radius=7, fill="#172126"
                    )
                    draw.text(
                        (37, 164), "Trial unsuccessful", font=body_font, fill="#ffcf9c"
                    )
                video.write(frame_image.tobytes())
        if encoder.wait():
            raise RuntimeError(f"FFmpeg failed to encode {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=DEFAULT_SIZE)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.task, args.trace, args.output)


if __name__ == "__main__":
    main()
