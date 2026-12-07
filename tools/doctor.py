"""Environment check for the NVIDIA generation host (and any dev machine).

    uv run python tools/doctor.py            # human-readable report, exit 1 if not ready
    uv run python tools/doctor.py --json     # machine-readable
    uv run python tools/doctor.py --camera 0 # also try to open camera 0

Checks, each with a fix hint: GPU / CUDA torch, StreamDiffusion (pinned commit),
TensorRT (only when gen.acceleration = "tensorrt"), onnxruntime GPU provider (content
safety), downloaded models (vision, safety classifier, approved generation weights in
the config), the effective config, and the license gate. "required" checks decide the
exit code for the selected generator (``--generator``, default: from the config).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

STREAMDIFFUSION_COMMIT = "4c90d9e437aa28cca7cae1acfab1e52157261939"
MIN_VRAM_GB = 12.0


@dataclass
class Check:
    name: str
    ok: bool
    required: bool
    detail: str
    fix: str = ""


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def check_gpu(need: bool) -> list[Check]:
    if not _has("torch"):
        return [
            Check(
                "torch",
                False,
                need,
                "not installed",
                "uv sync --extra cuda, then install CUDA torch (docs/CUDA_SETUP.md step 1)",
            )
        ]
    import torch

    out = [Check("torch", True, need, f"{torch.__version__}")]
    if not torch.cuda.is_available():
        out.append(
            Check(
                "CUDA",
                False,
                need,
                f"torch {torch.__version__} has no CUDA device (CPU build or driver missing)",
                "uv pip install --reinstall --index-url https://download.pytorch.org/whl/cu128 "
                "torch torchvision; update the NVIDIA driver",
            )
        )
        return out
    p = torch.cuda.get_device_properties(0)
    vram = p.total_memory / 2**30
    out.append(Check("CUDA", True, need, f"{p.name}, CUDA {torch.version.cuda}"))
    out.append(
        Check(
            "VRAM",
            vram >= MIN_VRAM_GB,
            need,
            f"{vram:.1f} GB",
            f"real-time SD1.5 + 2 ControlNets needs >= {MIN_VRAM_GB:g} GB (RTX 4090: 24 GB)",
        )
    )
    return out


def check_streamdiffusion(need: bool) -> Check:
    if not _has("streamdiffusion"):
        return Check(
            "StreamDiffusion",
            False,
            need,
            "not installed",
            'uv pip install --no-build-isolation "streamdiffusion @ '
            f'git+https://github.com/daydreamlive/StreamDiffusion@{STREAMDIFFUSION_COMMIT}"',
        )
    from importlib import metadata

    detail = "installed"
    try:
        dist = metadata.distribution("streamdiffusion")
        direct = dist.read_text("direct_url.json") or ""
        commit = json.loads(direct).get("vcs_info", {}).get("commit_id", "") if direct else ""
        detail = f"{dist.version} @ {commit[:9] or 'unknown commit'}"
        if commit and commit != STREAMDIFFUSION_COMMIT:
            return Check(
                "StreamDiffusion",
                False,
                need,
                detail + f" (expected {STREAMDIFFUSION_COMMIT[:9]})",
                "reinstall the pinned commit (docs/CUDA_SETUP.md step 2)",
            )
    except Exception:  # noqa: BLE001 - metadata is best effort
        pass
    try:
        from avb.gen.streamdiffusion_backend import prepare_streamdiffusion_imports

        prepare_streamdiffusion_imports()
        from streamdiffusion.wrapper import StreamDiffusionWrapper  # noqa: F401
    except Exception as e:  # ImportError or mediapipe.solutions AttributeError
        msg = str(e).strip() or repr(e)
        return Check(
            "StreamDiffusion import",
            False,
            need,
            msg,
            "reinstall pinned StreamDiffusion (docs/CUDA_SETUP.md step 2)",
        )
    return Check("StreamDiffusion", True, need, detail)


def check_streamdiffusionv2(need: bool, checkpoint: str) -> Check:
    if not _has("streamdiffusionv2"):
        return Check(
            "StreamDiffusionV2",
            False,
            need,
            "not installed",
            "see docs/CUDA_SETUP.md (StreamDiffusionV2 section); separate env from SD1.5",
        )
    ckpt = Path(checkpoint)
    if not ckpt.is_dir():
        return Check(
            "StreamDiffusionV2 checkpoint",
            False,
            need,
            f"missing {ckpt}",
            "huggingface-cli download jerryfeng/StreamDiffusionV2 "
            "--include 'wan_causal_dmd_v2v/*' --local-dir models/streamdiffusionv2",
        )
    return Check("StreamDiffusionV2", True, need, str(ckpt))


def check_tensorrt(need: bool) -> Check:
    if _has("tensorrt"):
        import tensorrt

        return Check("TensorRT", True, need, tensorrt.__version__)
    return Check(
        "TensorRT",
        False,
        need,
        "not installed (gen.acceleration = tensorrt)",
        'install TensorRT for your CUDA version, or set gen.acceleration = "xformers"',
    )


def check_onnx_gpu(gpu_host: bool) -> Check:
    if not _has("onnxruntime"):
        return Check("onnxruntime", False, True, "not installed", "uv sync")
    import onnxruntime as ort

    prov = ort.get_available_providers()
    gpu = "CUDAExecutionProvider" in prov
    return Check(
        "onnxruntime (content safety)",
        gpu or not gpu_host,
        False,
        f"{ort.__version__}, providers: {', '.join(prov)}",
        ""
        if gpu
        else "optional: uv pip uninstall onnxruntime && uv pip install onnxruntime-gpu "
        "(classifier ~73 ms on CPU, a few ms on GPU; D-27)",
    )


def _model_ids(cfg: Any, generation: bool) -> list[tuple[str, str]]:
    ids = [
        ("vision", cfg.vision.pose_model),
        ("vision", cfg.vision.seg_model),
    ]
    if cfg.vision.face_landmarks:
        ids.append(("vision", cfg.vision.face_model))
    if generation:
        g = cfg.gen
        for what, mid in (
            ("base model", g.base_model),
            ("LCM-LoRA", g.lcm_lora),
            ("VAE", g.vae_model),
            ("ControlNet pose", g.controlnet_pose),
            ("ControlNet canny", g.controlnet_canny),
            ("ControlNet depth", g.controlnet_depth),
        ):
            if mid:
                ids.append((what, mid))
    return ids


def check_models(cfg: Any, generation: bool, safety: bool) -> list[Check]:
    import fetch_models as fm

    models_dir = Path(cfg.models_dir)
    if not models_dir.is_absolute():
        models_dir = ROOT / models_dir
    entries = {e["id"]: e for e in fm.load_entries(models_dir / "manifest.toml")}
    out = []
    wanted = _model_ids(cfg, generation)
    for what, mid in wanted:
        e = entries.get(mid)
        if e is None:
            out.append(
                Check(f"model {mid}", False, True, f"{what}: not in manifest", "fix the config")
            )
            continue
        path = models_dir / e["file"]
        if e.get("hf_repo"):
            missing = [f for f in e["files"] if not (path / f).is_file()]
            ok = not missing
            detail = f"{what}: {path}" + (f" ({len(missing)} files missing)" if missing else "")
        else:
            ok = path.is_file()
            detail = f"{what}: {path}"
        flag = " --generation" if e.get("group") == "generation" else ""
        out.append(
            Check(
                f"model {mid}",
                ok and e.get("approved") is True,
                True,
                detail + ("" if e.get("approved") else " [NOT APPROVED]"),
                "" if ok else f"uv run python tools/fetch_models.py{flag}",
            )
        )
    if safety:
        mpath = models_dir / cfg.safety.model
        out.append(
            Check(
                "model nsfw classifier",
                mpath.is_file(),
                True,
                str(mpath),
                "" if mpath.is_file() else "uv run python tools/fetch_models.py",
            )
        )
    return out


def check_camera(index: int) -> Check:
    import cv2

    cap = cv2.VideoCapture(index)
    ok = bool(cap.isOpened()) and cap.read()[0]
    cap.release()
    return Check(
        f"camera {index}",
        ok,
        True,
        "delivers frames" if ok else "cannot open / no frames",
        "" if ok else "check the cable, camera permissions, or try another index",
    )


def check_licenses_gate() -> Check:
    import check_licenses

    errors = check_licenses.run(ROOT)
    return Check(
        "license gate",
        not errors,
        False,
        "OK" if not errors else f"{len(errors)} problem(s): {errors[0]}",
        "" if not errors else "see docs/CUDA_SETUP.md (license notes); add reviewed overrides",
    )


def run(config: str | None, generator: str | None, camera: int | None) -> dict[str, Any]:
    from avb.config import load_config

    over = {"generator": generator} if generator else {}
    cfg = load_config(config, over)
    gen = cfg.generator
    local_gen = gen == "streamdiffusion"
    local_v2 = gen == "streamdiffusionv2"
    gpu = local_gen or local_v2
    checks: list[Check] = [
        Check(
            "python",
            sys.version_info >= (3, 10),
            True,
            f"{sys.version.split()[0]} on {platform.platform()}",
        ),
        Check(
            "config",
            True,
            True,
            f"{config or '(defaults)'}: generator={gen}, gen={cfg.gen.width}x{cfg.gen.height}, "
            f"acceleration={cfg.gen.acceleration}",
        ),
    ]
    checks += check_gpu(gpu)
    if local_gen or _has("torch"):
        checks.append(check_streamdiffusion(local_gen))
        if cfg.gen.acceleration == "tensorrt":
            checks.append(check_tensorrt(local_gen))
    if local_v2:
        ckpt = cfg.gen.v2_checkpoint
        if not Path(ckpt).is_absolute():
            ckpt = str(Path(cfg.models_dir) / ckpt)
        checks.append(check_streamdiffusionv2(True, ckpt))
    safety_on = cfg.safety.checker == "onnx" or (
        cfg.safety.checker == "auto" and gen != "passthrough"
    )
    checks.append(check_onnx_gpu(gpu_host=gpu))
    checks += check_models(cfg, generation=local_gen, safety=safety_on)
    if camera is not None:
        checks.append(check_camera(camera))
    checks.append(check_licenses_gate())
    ready = all(c.ok for c in checks if c.required)
    return {"generator": gen, "ready": ready, "checks": [asdict(c) for c in checks]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", help="config.toml (default: config.toml if present)")
    ap.add_argument(
        "--generator",
        help="passthrough | streamdiffusion | streamdiffusionv2 | remote://host:port",
    )
    ap.add_argument("--camera", type=int, help="also try to open this camera index")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    config = a.config or (str(ROOT / "config.toml") if (ROOT / "config.toml").is_file() else None)
    report = run(config, a.generator, a.camera)
    if a.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        for c in report["checks"]:
            mark = "OK  " if c["ok"] else ("FAIL" if c["required"] else "warn")
            print(f"[{mark}] {c['name']}: {c['detail']}")
            if not c["ok"] and c["fix"]:
                print(f"       -> {c['fix']}")
        state = "READY" if report["ready"] else "NOT READY"
        print(f"\n{state} for generator = {report['generator']}")
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
