#!/usr/bin/env python3
"""Stitch CorridorKey alpha and foreground EXRs into a comparison MP4."""
import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np


def render_spec(value):
    label, separator, folder = value.partition("=")
    if not separator or not label.strip() or not folder:
        raise argparse.ArgumentTypeError("expected LABEL=RENDER_DIRECTORY")
    return label.strip(), Path(folder)


def sequences(folder):
    paths = []
    prefixes = []
    for kind in ("alpha", "fg"):
        directories = list(folder.glob(f"*_{kind}_exr"))
        if len(directories) != 1:
            raise ValueError(f"{folder} must contain exactly one {kind} EXR sequence")
        files = sorted(directories[0].glob("*.exr"))
        if not files or any(path.name != f"{kind}_{i:06d}.exr" for i, path in enumerate(files)):
            raise ValueError(f"Missing or unnumbered frames in {directories[0]}")
        prefixes.append(directories[0].name.removesuffix(f"_{kind}_exr"))
        paths.append(files)
    if prefixes[0] != prefixes[1]:
        raise ValueError(f"The matte and foreground sequences in {folder} are for different clips")
    return paths


def read_frame(path, channels):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    ndim = 2 if channels == 1 else 3
    if (image is None or image.ndim != ndim
            or (ndim == 3 and image.shape[-1] != channels)
            or not np.isfinite(image).all()):
        raise ValueError(f"Invalid EXR frame {path}")
    return image.astype(np.float32, copy=False)


def composite(fg, alpha, checker):
    # Match the default 50% green despill used by CorridorKey previews.
    b, g, r = np.moveaxis(fg, -1, 0)
    spill = np.maximum(g - 0.5 * (b + r), 0) * 0.5
    fg = np.stack((b + 0.5 * spill, g - spill, r + 0.5 * spill), axis=-1)
    linear = np.maximum(fg * alpha + checker * (1 - alpha), 0)
    return np.clip(np.where(linear <= 0.0031308, 12.92 * linear,
                            1.055 * linear ** (1 / 2.4) - 0.055), 0, 1)


def panel(image, label, size):
    if image.dtype != np.uint8:
        image = np.rint(image * 255).astype(np.uint8)
    frame = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    header = np.full((26, size[0], 3), 24, dtype=np.uint8)
    cv2.putText(header, label, (9, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (239, 239, 239), 1, cv2.LINE_AA)
    return np.concatenate((header, frame))


def stitch(source, output, renders, *, prefix=False, expected_frames=None):
    sequences_by_backend = [(label, *sequences(folder)) for label, folder in renders]
    count = len(sequences_by_backend[0][1])
    if expected_frames is not None and count != expected_frames:
        raise ValueError(f"Expected {expected_frames} render frames, found {count}")
    if any(len(a) != count or len(f) != count for _, a, f in sequences_by_backend):
        raise ValueError("All matte and foreground sequences must have the same frame count")
    metadata = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate", "-of", "json", str(source),
    ]))["streams"][0]
    fps = metadata["avg_frame_rate"]
    width = 456
    height = max(2, 2 * round(width * metadata["height"] / metadata["width"] / 2))
    size = (width, height)
    model_shape = read_frame(sequences_by_backend[0][1][0], 1).shape
    y, x = np.indices(model_shape)
    srgb = np.where((x // 16 + y // 16) % 2 == 0, 0.70, 0.44).astype(np.float32)
    checker = (((srgb + 0.055) / 1.055) ** 2.4)[..., None]
    output.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    try:
        with TemporaryDirectory(dir=output.parent) as temp:
            staged = Path(temp) / "review.mp4"
            command = [
                "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{width * (1 + len(renders))}x{2 * (height + 26)}",
                "-r", fps, "-i", "pipe:0", "-i", str(source),
                "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac",
                "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(staged),
            ]
            if prefix:
                command[-1:-1] = ["-t", f"{float(count / Fraction(fps)):.9f}"]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                try:
                    for i in range(count):
                        ok, original = capture.read()
                        if not ok:
                            raise ValueError(f"Source ended before render frame {i + 1}")
                        original_panel = panel(original, f"Source  {i + 1}/{count}", size)
                        source_column = np.zeros((2 * len(original_panel), width, 3), dtype=np.uint8)
                        start = len(original_panel) // 2
                        source_column[start:start + len(original_panel)] = original_panel
                        columns = [source_column]
                        for label, alphas, foregrounds in sequences_by_backend:
                            alpha = read_frame(alphas[i], 1).clip(0, 1)[..., None]
                            fg = read_frame(foregrounds[i], 3)
                            if alpha.shape[:2] != model_shape or fg.shape[:2] != model_shape:
                                raise ValueError("All render frames must share the same dimensions")
                            matte = panel(np.repeat(alpha, 3, axis=-1), f"{label} matte", size)
                            keyed = panel(composite(fg, alpha, checker), f"{label} composite", size)
                            columns.append(np.concatenate((matte, keyed)))
                        encoder.stdin.write(np.concatenate(columns, axis=1).tobytes())
                    if not prefix and capture.read()[0]:
                        raise ValueError("Render sequences end before the source video")
                finally:
                    encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("FFmpeg could not encode the review video")
            staged.replace(output)
    finally:
        capture.release()
    print(f"{output} ({count} frames at {fps} fps)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original constant-frame-rate clip")
    parser.add_argument("output", type=Path, help="Destination MP4")
    parser.add_argument("--render", action="append", required=True, type=render_spec,
                        metavar="LABEL=FOLDER", help="Alpha and foreground EXR output directory")
    parser.add_argument("--prefix", action="store_true",
                        help="Allow renders of the first frames of a longer source")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".mp4" or args.output.resolve() == args.source.resolve():
        parser.error("Output must be an MP4 path distinct from the source")
    stitch(args.source, args.output, args.render, prefix=args.prefix)


if __name__ == "__main__":
    main()
