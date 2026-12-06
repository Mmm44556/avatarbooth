"""Benchmark entry point for ``make bench``; writes ``reports/bench.json``.

Stages are added by later tasks (T-43 upscale, T-52 end-to-end, T-34 generation, T-80).
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "machine": platform.platform(),
        "python": sys.version.split()[0],
        "stages": {},
    }
    out = Path("reports") / "bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
