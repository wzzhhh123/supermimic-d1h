"""Render recorded D1H turns side by side with measured simulation speeds."""

import argparse
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mjlab.scene import Scene

from train import PRESETS, make_env

WIDTH, HEIGHT = 640, 480


def render(evaluation: Path, preset: str, output: Path, near: bool = False) -> None:
    prefix = f"{preset}_near" if near else preset
    with (
        np.load(evaluation / f"{prefix}_left.npz") as left,
        np.load(evaluation / f"{prefix}_right.npz") as right,
    ):
        records = [dict(left), dict(right)]

    model = Scene(make_env(preset).scene, "cpu").compile()
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    model.vis.quality.shadowsize = 2048
    data = mujoco.MjData(model)
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    cameras = []
    for record in records:
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.azimuth = 135
        camera.elevation = -26
        camera.distance = 2.3
        camera.lookat[:] = (*record["qpos"][:, :2].mean(axis=0), 0.27)
        cameras.append(camera)

    fps = round(float(records[0]["fps"]))
    assert fps == round(float(records[1]["fps"]))
    frame_count = max(len(record["qpos"]) for record in records)
    title_font = ImageFont.load_default(size=22)
    body_font = ImageFont.load_default(size=18)
    output.parent.mkdir(parents=True, exist_ok=True)
    encode = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{2 * WIDTH}x{HEIGHT}",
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
        subprocess.Popen(encode, stdin=subprocess.PIPE) as encoder,
    ):
        assert encoder.stdin is not None
        with encoder.stdin as video:
            for frame in range(frame_count):
                canvas = Image.new("RGB", (2 * WIDTH, HEIGHT))
                for index, (record, camera) in enumerate(
                    zip(records, cameras, strict=True)
                ):
                    record_frame = min(frame, len(record["qpos"]) - 1)
                    data.qpos[:] = record["qpos"][record_frame]
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    image = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(image)
                    draw.rounded_rectangle(
                        (14, 14, 389, 108), radius=10, fill="#172126"
                    )
                    vx_target, yaw_target = record["target"]
                    vx, yaw = record["speeds"][record_frame]
                    direction = "Left turn" if index == 0 else "Right turn"
                    draw.text(
                        (27, 20),
                        f"{direction}  |  {preset}  |  {record_frame / fps:04.1f} s",
                        font=title_font,
                        fill="#edf6f7",
                    )
                    draw.text(
                        (27, 54),
                        f"Target     {vx_target:.2f} m/s    {yaw_target:+.2f} rad/s",
                        font=body_font,
                        fill="#c7d5db",
                    )
                    draw.text(
                        (27, 78),
                        f"Measured  {vx:.2f} m/s    {yaw:+.2f} rad/s",
                        font=body_font,
                        fill="#8ce0d0",
                    )
                    if (
                        not bool(record["completed"])
                        and frame >= len(record["qpos"]) - 1
                    ):
                        draw.text(
                            (27, 120),
                            "Rollout ended early",
                            font=title_font,
                            fill="#ffcf9c",
                            stroke_width=2,
                            stroke_fill="#172126",
                        )
                    canvas.paste(image, (index * WIDTH, 0))
                video.write(canvas.tobytes())
        if encoder.wait():
            raise RuntimeError(f"ffmpeg failed to encode {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("preset", choices=PRESETS)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--near", action="store_true", help="Render two nearby commands"
    )
    args = parser.parse_args()
    render(args.evaluation, args.preset, args.output, args.near)


if __name__ == "__main__":
    main()
