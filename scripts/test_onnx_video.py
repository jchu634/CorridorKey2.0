#!/usr/bin/env python3
"""Render CorridorKey through selected backends, time each run, and stitch a review MP4."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic

from stitch_review import stitch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLIP = ROOT / "test/teatsofsteel/04_1a_4k_24fps_rec709_prores4444.mov"
LABELS = {"iron": "NPU (IRON)", "npu": "NPU (IRON)", "cpu": "FP32 CPU", "migraphx": "ROCm ONNX", "rocm": "ROCm native"}
NATIVE_BACKENDS = {"rocm", "iron", "npu"}
GRAPHS = ("cradio", "moge", "rvm", "stage1", "stage2")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least one")
    return number


def choose_backends(defaults):
    choices = {str(number): backend for number, backend in enumerate(LABELS, start=1)}
    print("Workloads")
    for number, backend in choices.items():
        print(f"  {number}. {LABELS[backend]} ({backend})")
    while True:
        answer = input(f"Choose workloads by number or name, separated by spaces or commas "
                       f"[{', '.join(defaults)}], or enter all: ").strip().lower()
        if not answer:
            return defaults
        if answer == "all":
            return list(LABELS)
        selected = [choices.get(token, token) for token in answer.replace(",", " ").split()]
        if selected and all(backend in LABELS for backend in selected) and len(set(selected)) == len(selected):
            return selected
        print("Enter one or more distinct workloads from the menu.")


def clip_metadata(source, limit):
    sys.path.insert(0, str(ROOT))
    from corridorkey.runtime import InferenceConfig
    from corridorkey.video_io import probe_video_meta

    cfg = InferenceConfig()
    return probe_video_meta(
        str(source), num_frames=limit, shape_quantum=cfg.shape_quantum,
        native_resolution=True, start_mode="begin", seed=cfg.seed, model_scale=1.0,
        linear_brightness=cfg.linear_brightness, linear_contrast=cfg.linear_contrast,
        linear_contrast_pivot=cfg.linear_contrast_pivot,
    )


def validate_bundle(bundle, height, width, frames):
    manifest = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    actual = tuple(manifest.get(key) for key in ("version", "height", "width", "frames"))
    expected = (1, height, width, frames)
    if actual != expected:
        raise ValueError(f"{bundle} has bundle signature {actual}, expected {expected}")
    for name in GRAPHS:
        path = bundle / f"{name}.onnx"
        if not path.is_file():
            raise FileNotFoundError(path)


def cache_name(height, width, frames):
    from corridorkey.runtime import RuntimePaths

    paths = RuntimePaths.from_package(ROOT)
    files = [
        paths.weights, paths.foundation_stats, paths.rvm_ckpt, paths.moge_checkpoint,
        paths.cradio_dir / "model.safetensors", ROOT / "export_onnx.py",
    ]
    for directory in (ROOT / "corridorkey", ROOT / "third_party/MoGe/moge", paths.cradio_dir):
        files.extend(sorted(directory.rglob("*.py")))
    stamp = hashlib.sha256()
    for file in files:
        stat = file.stat()
        stamp.update(f"{file}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return f"{width}x{height}-t{frames}-{stamp.hexdigest()[:12]}"


def logged_run(command, path, env=None):
    with path.open("w", encoding="utf-8") as log:
        print(subprocess.list2cmdline([str(arg) for arg in command]), file=log, flush=True)
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    return result.returncode


def resolve_backend_python(args, backend):
    if backend == "rocm":
        if args.rocm_python is not None:
            return args.rocm_python.resolve(strict=True)
        try:
            import torch
            if torch.version.hip and torch.cuda.is_available():
                return Path(sys.executable)
        except Exception:
            pass
        candidate = ROOT / "tmp/pytorch-rocm/Scripts/python.exe"
        if candidate.is_file():
            return candidate
        return Path(sys.executable)
    if backend in ("iron", "npu"):
        if args.iron_python is not None:
            return args.iron_python.resolve(strict=True)
        try:
            from corridorkey.npu_backend import npu_available
            if npu_available():
                return Path(sys.executable)
        except Exception:
            pass
        candidate = ROOT / "tmp/ironenv/Scripts/python.exe"
        if candidate.is_file():
            return candidate
        return Path(sys.executable)
    return Path(sys.executable)


def check_backend(backend, python_exe: Path):
    same_exe = python_exe.resolve() == Path(sys.executable).resolve()
    if backend in ("iron", "npu"):
        if same_exe:
            from corridorkey.npu_backend import npu_available
            ok = npu_available()
        else:
            probe = subprocess.run(
                [str(python_exe), "-c",
                 "from corridorkey.npu_backend import npu_available; import sys; sys.exit(0 if npu_available() else 1)"],
                cwd=ROOT, capture_output=True, text=True,
            )
            ok = (probe.returncode == 0)
        if not ok:
            raise RuntimeError(
                f"AMD XDNA2 NPU runtime is not ready in {python_exe} "
                "(need XRT/IRON env and corridorkey/npu_ops.dll)."
            )
    if backend == "rocm":
        if same_exe:
            import torch
            if not torch.version.hip:
                raise RuntimeError(
                    f"{python_exe} has PyTorch {torch.__version__}. "
                    "Native ROCm needs a ROCm build of PyTorch (pass --rocm-python)."
                )
            if not torch.cuda.is_available():
                raise RuntimeError(f"PyTorch ROCm {torch.version.hip} could not access a GPU.")
        else:
            probe = subprocess.run(
                [str(python_exe), "-c",
                 "import torch, sys; assert torch.version.hip and torch.cuda.is_available(), "
                 "f'torch={torch.__version__} hip={torch.version.hip} cuda={torch.cuda.is_available()}'"],
                cwd=ROOT, capture_output=True, text=True,
            )
            if probe.returncode != 0:
                raise RuntimeError(f"ROCm check failed in {python_exe}: {(probe.stderr or probe.stdout).strip()}")


def render_command(args, backend, python_exe, source, output, bundle, frames, stride, count):
    command = [
        str(python_exe), "-u", ROOT / "infer.py", "--input", source, "--output_dir", output,
        "--hann_chunk", str(frames), "--hann_stride", str(stride), "--num_frames", str(count),
        "--output_format", "exr", "--exr_dtype", "float", "--outputs", "alpha", "fg",
    ]
    if args.hint_first_frame is not None:
        command.extend(("--hint_first_frame", args.hint_first_frame))
    env = os.environ.copy()
    if backend in ("iron", "npu"):
        command.extend(("--device", "npu"))
    elif backend == "rocm":
        command.extend(("--device", "rocm", "--pytorch_precision", args.rocm_precision))
        if args.rocm_low_vram:
            command.extend(("--low_vram", "--low_vram_foundation_chunk", "1"))
        env.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
        env.setdefault("MIOPEN_FIND_MODE", "FAST")
    else:
        command.extend(("--onnx_bundle", bundle, "--onnx_backend", backend))
    if backend == "migraphx":
        command.extend(("--migraphx_bin", args.migraphx_bin, "--rocm_bin", args.rocm_bin))
        bins = (args.migraphx_bin, args.rocm_bin, *args.rocm_extra_bin)
        env["PATH"] = os.pathsep.join((*map(str, bins), env.get("PATH", "")))
        env.setdefault("MIOPEN_DEBUG_GCN_ASM_KERNELS", "0")
        env.setdefault("MIGRAPHX_DISABLE_PASSES", "eliminate_contiguous")
    return command, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_CLIP)
    parser.add_argument("--backends", nargs="+", choices=LABELS, default=["cpu", "iron"])
    parser.add_argument("--interactive", action="store_true",
                        help="Choose workloads at a prompt. Enter accepts --backends as the default.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "out-review")
    bundles = parser.add_mutually_exclusive_group()
    bundles.add_argument("--bundle", type=Path, help="Use an existing bundle with matching dimensions")
    bundles.add_argument("--bundle-cache", type=Path, default=ROOT / "weights/onnx-cache")
    parser.add_argument("--window", type=positive_int, default=2)
    parser.add_argument("--stride", type=positive_int)
    extent = parser.add_mutually_exclusive_group()
    extent.add_argument("--num-frames", type=positive_int, default=8,
                        help="Render the first N frames (default 8)")
    extent.add_argument("--all-frames", action="store_true")
    parser.add_argument("--hint-first-frame", type=Path)
    parser.add_argument("--migraphx-bin", type=Path)
    parser.add_argument("--rocm-bin", type=Path)
    parser.add_argument("--rocm-extra-bin", type=Path, action="append", default=[],
                        help="Additional DLL directory for ONNX ROCm (repeatable)")
    parser.add_argument("--rocm-python", type=Path,
                        help="Python executable with PyTorch ROCm (auto-detects tmp/pytorch-rocm).")
    parser.add_argument("--iron-python", type=Path,
                        help="Python executable with XRT/IRON NPU env (auto-detects tmp/ironenv).")
    parser.add_argument("--rocm-precision", choices=("bf16", "fp32"), default="bf16",
                        help="Compute precision for native ROCm backend (default: bf16).")
    parser.add_argument("--rocm-low-vram", action="store_true",
                        help="Force staged low-VRAM mode on native ROCm.")
    parser.add_argument("--verify-export", action="store_true",
                        help="Compare newly exported graphs to PyTorch")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without exporting or rendering")
    args = parser.parse_args()

    if len(set(args.backends)) != len(args.backends):
        parser.error("Pass each backend at most once")
    if args.interactive:
        try:
            args.backends = choose_backends(args.backends)
        except EOFError:
            parser.error("No workload selection received. Use --backends for unattended runs.")
    if "migraphx" in args.backends and not (args.migraphx_bin and args.rocm_bin):
        parser.error("MIGraphX needs --migraphx-bin and --rocm-bin")
    path_keys = ["hint_first_frame"]
    if "migraphx" in args.backends:
        path_keys.extend(("migraphx_bin", "rocm_bin"))
        args.rocm_extra_bin = [path.resolve(strict=True) for path in args.rocm_extra_bin]
    for key in path_keys:
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.resolve(strict=True))
    source = args.input.resolve(strict=True)
    meta = clip_metadata(source, -1 if args.all_frames else args.num_frames)
    count = meta["num_frames"]
    if count < 1 or min(meta["native_hw"]) < 1:
        parser.error(f"Could not read dimensions or frame count from {source}")
    height, width = meta["shape_hw"]
    frames = min(args.window, count)
    stride = args.stride if args.stride is not None else max(1, frames // 2)
    if stride > frames:
        parser.error("Stride must be at most the effective window length")
    unavailable = {}
    backend_pythons = {backend: resolve_backend_python(args, backend) for backend in args.backends}
    if not args.dry_run:
        for backend in args.backends:
            try:
                check_backend(backend, backend_pythons[backend])
            except RuntimeError as error:
                unavailable[backend] = str(error)
    bundle = None
    if any(backend not in NATIVE_BACKENDS and backend not in unavailable for backend in args.backends):
        bundle = (args.bundle.resolve() if args.bundle else
                  args.bundle_cache.resolve() / cache_name(height, width, frames))

    print(f"Source {meta['native_hw'][1]}x{meta['native_hw'][0]}, native model input padded to {width}x{height}")
    print(f"{count} frames, Hann window {frames}, stride {stride}, backends {', '.join(args.backends)}")
    if bundle is not None:
        print(f"Bundle {bundle}")
        if bundle.exists() or args.bundle:
            validate_bundle(bundle, height, width, frames)
    if args.dry_run:
        return 0

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=f"{source.stem}-", dir=output))
    results = [f"{count} frames at {width}x{height} padded, Hann window {frames}, stride {stride}",
               "Backend wall times include model load, compilation, inference and EXR writes.",
               "ONNX export and review stitching are timed separately."]
    bundle_ready = bundle is None or bundle.exists()
    if bundle is not None and bundle_ready:
        results.append("ONNX export: reused cached or supplied bundle")
    if not bundle_ready:
        command = [
            sys.executable,
            "-u", ROOT / "export_onnx.py", "--height", str(height), "--width", str(width),
            "--frames", str(frames), "--output", bundle,
        ]
        if args.verify_export:
            command.append("--verify")
        log = run / "export.log"
        print(f"Exporting bundle. Log at {log}", flush=True)
        started = monotonic()
        status = logged_run(command, log)
        bundle_ready = bundle.exists()
        result = f"ONNX export: {monotonic() - started:.1f}s, exit={status}, logs={log}"
        results.append(result)
        print(result, flush=True)
        if bundle_ready:
            validate_bundle(bundle, height, width, frames)

    completed = []
    for backend in args.backends:
        log = run / f"{backend}.log"
        if backend in unavailable:
            reason = unavailable[backend]
            log.write_text(reason + "\n", encoding="utf-8")
            result = f"{LABELS[backend]} unavailable. {reason} logs={log}"
            results.append(result)
            print(result, flush=True)
            continue
        if backend not in NATIVE_BACKENDS and not bundle_ready:
            result = f"{LABELS[backend]} skipped after ONNX export failure"
            results.append(result)
            print(result, flush=True)
            continue
        command, env = render_command(
            args, backend, backend_pythons[backend], source, run / backend, bundle, frames, stride, count
        )
        print(f"Running {LABELS[backend]}. Log at {log}", flush=True)
        started = monotonic()
        with TemporaryDirectory(prefix=f"{backend}-scratch-", dir=run,
                                ignore_cleanup_errors=True) as scratch:
            env.update(TMPDIR=scratch, TEMP=scratch, TMP=scratch)
            status = logged_run(command, log, env)
        result = f"{LABELS[backend]} exit={status} elapsed={monotonic() - started:.1f}s logs={log}"
        results.append(result)
        print(result, flush=True)
        if status == 0:
            completed.append((LABELS[backend], run / backend))
    summary = run / "results.txt"
    stitch_failed = False
    if completed:
        started = monotonic()
        try:
            stitch(source, run / "review.mp4", completed, prefix=not args.all_frames,
                   expected_frames=count)
        except Exception as error:
            stitch_failed = True
            results.append(f"Review stitching failed after {monotonic() - started:.1f}s: {error}")
        else:
            results.append(f"Review stitching: {monotonic() - started:.1f}s")
    summary.write_text("\n".join(results) + "\n", encoding="utf-8")
    print("\nFinal summary")
    print("\n".join(results))
    print(f"Timing report {summary}")
    return int(stitch_failed or len(completed) != len(args.backends))


if __name__ == "__main__":
    raise SystemExit(main())
