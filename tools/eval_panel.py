"""Quality evaluation panel (SPEC 5, T-62).

For one video: side-by-side video (input crop | raw generation | after temporal
stabilization) plus an HTML page with flicker, warp_error and identity_proxy, per frame
and on average, so people can compare theme parameters.

    uv run python tools/eval_panel.py --source fixtures/synthetic/crossing.avi \\
        --generator passthrough --theme jade_tide --out reports/eval/crossing

Output goes to reports/ (git-ignored). On real-person fixtures the outputs contain
people's likeness: keep them out of git and delete them when no longer needed.
Synthetic fixtures (with a ``.json`` next to the video) use ground-truth vision, since
MediaPipe does not see the geometric people; real videos use MediaPipe.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from avb.booth.conditioning import Conditioner  # noqa: E402
from avb.booth.metrics import flicker, identity_proxy, warp_error  # noqa: E402
from avb.booth.temporal import TemporalStabilizer  # noqa: E402
from avb.booth.theme import ThemeLibrary  # noqa: E402
from avb.core.capture import VideoSource  # noqa: E402
from avb.core.types import GenRequest  # noqa: E402


def _vision(source: Path, models_dir: Path, mode: str) -> Any:
    meta = source.with_suffix(".json")
    if mode == "groundtruth" or (mode == "auto" and meta.is_file()):
        import make_synthetic_fixtures as msf
        from fixture_vision import GroundTruthVision

        return GroundTruthVision(msf.load_fixture(source.stem, source.parent))
    from avb.config import load_config
    from avb.core.vision import Vision

    return Vision.from_config(load_config(None).vision, models_dir)


def _face_detectors(models_dir: Path, enabled: bool) -> list[Any] | None:
    if not enabled:
        return None
    from avb.core.models import ModelNotAvailable, resolve_model
    from avb.core.vision import MediaPipeFace

    try:
        path = resolve_model("mp-face-landmarker", models_dir)
    except ModelNotAvailable:
        return None
    return [MediaPipeFace(path, 1) for _ in range(3)]  # input / raw / processed streams


def evaluate(
    source: Path,
    generator: Any,
    theme_params: Any,
    gen_size: tuple[int, int] = (512, 896),
    frames: int | None = None,
    vision_mode: str = "auto",
    models_dir: Path = ROOT / "models",
    identity: bool = True,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Returns (metrics, side-by-side frames)."""
    gw, gh = gen_size
    vision = _vision(source, models_dir, vision_mode)
    cond = Conditioner(
        gw, gh, controls=tuple(c.kind for c in theme_params.controlnets) or ("pose",)
    )
    stab = TemporalStabilizer()
    generator.load_theme(theme_params)
    faces = _face_detectors(models_dir, identity)
    per: list[dict[str, Any]] = []
    panels: list[np.ndarray] = []
    prev: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    with VideoSource(source) as src:
        for fid, ts, rgb in src:
            if frames is not None and fid >= frames:
                break
            c = cond(rgb, vision.process(fid, ts, rgb))
            raw = generator.generate(GenRequest(fid, ts, c.image, c.control, "eval", 0)).image
            out = stab(raw, c.image)
            row: dict[str, Any] = {"frame": fid}
            if prev is not None:
                cam0, raw0, out0 = prev
                row["flicker_raw"] = flicker(raw0, raw, cam0, c.image)
                row["flicker_out"] = flicker(out0, out, cam0, c.image)
                if c.mask.max() >= 0.5:
                    row["warp_error_raw"] = warp_error(raw0, raw, cam0, c.image, c.mask)
                    row["warp_error_out"] = warp_error(out0, out, cam0, c.image, c.mask)
            if faces is not None:
                found = [
                    f.detect(img, ts) for f, img in zip(faces, (c.image, raw, out), strict=True)
                ]
                if all(found):
                    s = np.array([gw, gh], np.float32)
                    ref = found[0][0] * s
                    row["identity_raw"] = identity_proxy(ref, found[1][0] * s)
                    row["identity_out"] = identity_proxy(ref, found[2][0] * s)
            per.append(row)
            panels.append(np.hstack([c.image, raw, out]))
            prev = (c.image, raw, out)
    if faces:
        for f in faces:
            f.close()

    def mean(key: str) -> float | None:
        vals = [r[key] for r in per if key in r and not np.isnan(r[key])]
        return round(float(np.mean(vals)), 4) if vals else None

    summary = {
        k: mean(k)
        for k in (
            "flicker_raw",
            "flicker_out",
            "warp_error_raw",
            "warp_error_out",
            "identity_raw",
            "identity_out",
        )
    }
    if summary["flicker_raw"] and summary["flicker_out"] is not None:
        summary["flicker_reduction"] = round(1 - summary["flicker_out"] / summary["flicker_raw"], 4)
    summary["frames"] = len(per)
    summary["faces_measured"] = sum(1 for r in per if "identity_raw" in r)
    return {"summary": summary, "per_frame": per}, panels


def _svg(per: list[dict[str, Any]], keys: tuple[str, str], w: int = 640, h: int = 160) -> str:
    vals = [[r.get(k) for r in per] for k in keys]
    flat = [v for vs in vals for v in vs if v is not None and not np.isnan(v)]
    if not flat:
        return "<p>(no data)</p>"
    top = max(flat) * 1.1 or 1.0
    n = max(len(per) - 1, 1)
    lines = []
    for vs, color in zip(vals, ("#e66", "#6c6"), strict=True):
        pts = " ".join(
            f"{i * w / n:.1f},{h - v / top * h:.1f}"
            for i, v in enumerate(vs)
            if v is not None and not np.isnan(v)
        )
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.5" points="{pts}"/>')
    return (
        f'<svg width="{w}" height="{h}" style="background:#222">{"".join(lines)}</svg>'
        f'<div><span style="color:#e66">{keys[0]}</span> / '
        f'<span style="color:#6c6">{keys[1]}</span></div>'
    )


def write_report(
    result: dict[str, Any], panels: list[np.ndarray], out_dir: Path, title: str, fps: float = 30.0
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if panels:
        h, w = panels[0].shape[:2]
        vw = cv2.VideoWriter(
            str(out_dir / "side_by_side.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
        )
        for p in panels:
            vw.write(cv2.cvtColor(p, cv2.COLOR_RGB2BGR))
        vw.release()
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>" for k, v in result["summary"].items()
    )
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{background:#111;color:#ddd;font-family:sans-serif;margin:2em}}
td{{padding:2px 12px;border-bottom:1px solid #333}}video{{max-width:100%}}</style></head><body>
<h1>{html.escape(title)}</h1>
<p>左：輸入裁切 ｜ 中：原始生成 ｜ 右：時間穩定後。flicker 越低越不閃；warp_error 越低越連貫；
identity_proxy 是臉部比例差異（越低越像本人，非人臉辨識）。</p>
<video src="side_by_side.mp4" controls loop muted></video>
<h2>平均</h2><table>{rows}</table>
<h2>flicker（每幀）</h2>{_svg(result["per_frame"], ("flicker_raw", "flicker_out"))}
<h2>warp_error（每幀）</h2>{_svg(result["per_frame"], ("warp_error_raw", "warp_error_out"))}
<h2>identity_proxy（每幀）</h2>{_svg(result["per_frame"], ("identity_raw", "identity_out"))}
</body></html>"""
    (out_dir / "index.html").write_text(page, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    from avb.config import load_config
    from avb.gen.factory import create_generator

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True)
    ap.add_argument("--generator", default="passthrough")
    ap.add_argument("--theme", default="nebula_comets")
    ap.add_argument("--frames", type=int)
    ap.add_argument("--vision", default="auto", choices=("auto", "mediapipe", "groundtruth"))
    ap.add_argument("--no-identity", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    cfg = load_config(None, {"generator": args.generator})
    source = Path(args.source)
    theme = ThemeLibrary(ROOT / "themes").get(args.theme)
    gen = create_generator(cfg.generator, cfg.gen, cfg.models_dir)
    result, panels = evaluate(
        source,
        gen,
        theme.params,
        (cfg.gen.width, cfg.gen.height),
        args.frames,
        args.vision,
        identity=not args.no_identity,
    )
    gen.close()
    out = Path(args.out or ROOT / "reports" / "eval" / f"{source.stem}_{args.theme}")
    write_report(result, panels, out, f"{source.name} · {theme.name} · {args.generator}")
    print(json.dumps(result["summary"], indent=2))
    print(f"wrote {out / 'index.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
