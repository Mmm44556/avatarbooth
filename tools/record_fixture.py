"""Record a real-person test fixture (T-14, SPEC 5). Run by a human, with consent.

Writes ``<scenario>_<timestamp>.mp4`` + ``.json`` (settings, measured fps, consent
reference) into ``fixtures/real/`` and appends a line to ``fixtures/real/README.md``.

Safeguards:
- refuses to record without ``--consent-ref`` (e.g. the ID of the signed consent form; do
  not put names here) and ``--confirm-consent`` (everyone in frame agreed);
- refuses to write inside the git repo unless the destination is git-ignored, so footage
  of people can never be committed by accident.

Examples:
  uv run python tools/record_fixture.py --list
  uv run python tools/record_fixture.py --scenario single_slow --consent-ref CF-2026-001 \\
      --confirm-consent --preview
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "fixtures" / "real"
sys.path.insert(0, str(ROOT / "src"))

from avb.core.capture import CaptureError, FrameSource, open_source  # noqa: E402


@dataclass(frozen=True)
class Scenario:
    name: str
    seconds: float
    people: str
    instructions: str


SCENARIOS = {
    s.name: s
    for s in [
        Scenario(
            "single_slow",
            25,
            "1",
            "One person enters, faces the camera, moves slowly (turn, wave, raise each hand "
            "for ~1 s), then leaves.",
        ),
        Scenario(
            "single_fast_close",
            25,
            "1",
            "One person moves quickly (jump, spin, fast arm swings), then walks up close to "
            "the camera until the face fills much of the frame, then steps back.",
        ),
        Scenario(
            "two_people",
            25,
            "2",
            "Two people stand side by side, swap places (crossing in front of each other), "
            "each raises a hand at least once, and both make the photo frame gesture.",
        ),
        Scenario(
            "multi_enter_exit",
            30,
            "3+",
            "People enter and leave one at a time at different moments; at least once three "
            "people are in frame together; include someone walking by in the background.",
        ),
    ]
}


class RecordError(RuntimeError):
    pass


def _git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


def check_not_committable(path: Path, repo: Path = ROOT) -> None:
    """Raise unless ``path`` is outside the git work tree or ignored by git."""
    path = path.resolve()
    try:
        path.relative_to(repo.resolve())
    except ValueError:
        return  # outside the repo
    try:
        top = _git(["rev-parse", "--show-toplevel"], repo)
    except FileNotFoundError:
        return  # no git installed: nothing can be committed by it
    if top.returncode != 0:
        return  # not a git repo
    if _git(["check-ignore", "-q", str(path)], repo).returncode != 0:
        raise RecordError(
            f"{path} is inside the repo and NOT git-ignored; refusing to record people "
            "there (add it to .gitignore or choose another --out)"
        )


def check_consent(consent_ref: str | None, confirmed: bool) -> str:
    if not consent_ref or not consent_ref.strip():
        raise RecordError("--consent-ref is required (ID of the signed consent record)")
    if not confirmed:
        raise RecordError(
            "--confirm-consent is required: confirm that everyone who will appear in the "
            "recording agreed to its use for development testing"
        )
    return consent_ref.strip()


def record(
    source: FrameSource,
    out_path: Path,
    seconds: float,
    fps: float,
    preview: bool = False,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Copy frames from ``source`` into an MP4 until ``seconds`` of source time elapsed."""
    writer = None
    frames, first_ts, last_ts = 0, None, None
    t0 = clock()
    try:
        while True:
            got = source.read()
            if got is None:
                break
            _, ts, rgb = got
            first_ts = ts if first_ts is None else first_ts
            if ts - first_ts >= seconds * 1000:
                break
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if writer is None:
                h, w = bgr.shape[:2]
                out_path.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
                )
                if not writer.isOpened():
                    raise RecordError(f"cannot open video writer for {out_path}")
            writer.write(bgr)
            frames += 1
            last_ts = ts
            if preview:
                shown = cv2.flip(bgr, 1)
                left = seconds - (ts - first_ts) / 1000
                cv2.circle(shown, (30, 30), 12, (0, 0, 255), -1)
                cv2.putText(
                    shown, f"REC {left:4.1f}s  (q = stop)", (50, 40), 0, 0.9, (0, 0, 255), 2
                )
                cv2.imshow("record_fixture", shown)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()
    if frames == 0:
        raise RecordError("no frames captured")
    span_s = ((last_ts or 0) - (first_ts or 0)) / 1000
    measured = (frames - 1) / span_s if span_s > 0 else float(fps)
    return {
        "frames": frames,
        "source_seconds": round(span_s, 3),
        "wall_seconds": round(clock() - t0, 3),
        "nominal_fps": fps,
        "measured_fps": round(measured, 2),
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
    }


def append_log(log: Path, meta: dict[str, Any]) -> None:
    if not log.exists():
        log.write_text(
            "# Real-person fixtures (local only, never committed)\n\n"
            "See fixtures/README.md for the procedure. One row per recording.\n\n"
            "| file | scenario | date | people | consent ref | resolution | fps | notes |\n"
            "|---|---|---|---|---|---|---|---|\n",
            encoding="utf-8",
        )
    row = (
        f"| {meta['file']} | {meta['scenario']} | {meta['recorded_at']} | {meta['people']} "
        f"| {meta['consent_ref']} | {meta['width']}x{meta['height']} "
        f"| {meta['measured_fps']} | {meta['notes']} |\n"
    )
    with log.open("a", encoding="utf-8") as f:
        f.write(row)


def main(argv: list[str] | None = None, now: Callable[[], datetime] = datetime.now) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", action="store_true", help="list scenarios and exit")
    ap.add_argument("--scenario", choices=sorted(SCENARIOS))
    ap.add_argument("--source", default="0", help="camera index (default 0) or a video file")
    ap.add_argument("--seconds", type=float, help="override the scenario's duration")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--consent-ref", help="ID of the signed consent record (no names)")
    ap.add_argument("--confirm-consent", action="store_true")
    ap.add_argument("--notes", default="", help="lighting, camera model, location ...")
    ap.add_argument("--preview", action="store_true", help="show a mirrored preview window")
    args = ap.parse_args(argv)

    if args.list:
        for s in SCENARIOS.values():
            print(f"{s.name:18s} {s.seconds:>4.0f}s  people={s.people:3s} {s.instructions}")
        return 0
    if not args.scenario:
        ap.error("--scenario is required (see --list)")
    scn = SCENARIOS[args.scenario]
    try:
        consent = check_consent(args.consent_ref, args.confirm_consent)
        check_not_committable(args.out)
        cam = None
        if args.source.isdigit():
            cam = argparse.Namespace(
                width=args.width,
                height=args.height,
                fps=int(args.fps),
                manual_exposure=False,
                exposure=None,
                white_balance=None,
            )
        source = open_source(args.source, camera=cam)
    except (RecordError, CaptureError) as e:
        print(f"record_fixture: {e}", file=sys.stderr)
        return 1

    seconds = args.seconds or scn.seconds
    stamp = now().strftime("%Y%m%d-%H%M%S")
    video = args.out / f"{scn.name}_{stamp}.mp4"
    print(f"Scenario {scn.name} ({seconds:.0f}s, {scn.people} people): {scn.instructions}")
    try:
        stats = record(source, video, seconds, args.fps, preview=args.preview)
    except RecordError as e:
        print(f"record_fixture: {e}", file=sys.stderr)
        return 1
    finally:
        source.close()

    meta = {
        "file": video.name,
        "scenario": scn.name,
        "instructions": scn.instructions,
        "people": scn.people,
        "recorded_at": now().isoformat(timespec="seconds"),
        "consent_ref": consent,
        "source": args.source,
        "requested": {"width": args.width, "height": args.height, "fps": args.fps},
        "machine": platform.platform(),
        "notes": args.notes,
        **stats,
    }
    video.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    append_log(args.out / "README.md", meta)
    if abs(stats["measured_fps"] - args.fps) > 0.1 * args.fps:
        print(
            f"warning: measured {stats['measured_fps']} fps vs nominal {args.fps}; the file "
            "plays at the nominal rate. Re-record with --fps matching the camera.",
            file=sys.stderr,
        )
    print(f"wrote {video} ({stats['frames']} frames) + .json; logged in {args.out / 'README.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
