"""Repair .pth files in the project venv that carry the macOS UF_HIDDEN flag.

Recent CPython patch releases skip hidden .pth files, so the editable install
(``import avb``) breaks. On this dev machine the project sits on an iCloud-synced Desktop
and the flag kept coming back on the same files; see docs/PROGRESS.md (T-11).
Recommended layout there: real venv in ``.venv.nosync`` (ignored by iCloud) with a
``.venv`` symlink to it. Safe no-op on other platforms or when nothing is hidden.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    hidden = getattr(stat, "UF_HIDDEN", 0)
    if sys.platform != "darwin" or not hidden:
        return 0
    fixed = []
    for pth in (ROOT / ".venv").glob("lib/python*/site-packages/*.pth"):
        if pth.stat().st_flags & hidden:
            # Clearing the flag in place is not enough on an iCloud-synced folder: the sync
            # daemon re-applies it to the same inode within seconds. Replace the file.
            tmp = pth.with_name(pth.name + ".venvfix")
            tmp.write_bytes(pth.read_bytes())
            os.chflags(tmp, tmp.stat().st_flags & ~hidden)
            os.replace(tmp, pth)
            fixed.append(pth.name)
    if fixed:
        print(f"venv_fix: cleared hidden flag on {', '.join(fixed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
