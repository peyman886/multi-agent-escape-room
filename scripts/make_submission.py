"""Packs the course submission: submission/MA_HW1_Peyman_Naseri_405922512.zip.

Contains every tracked file of the repository (code, config, results, docs, web app) plus the built report
(report.html, report.pdf) and demo.mp4. Secrets (.env) and course material are never tracked, so never packed.

    uv run python scripts/make_submission.py
"""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "MA_HW1_Peyman_Naseri_405922512"
EXTRA = ["report/report.html", "report/report.pdf", "demo.mp4"]


def main() -> None:
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    files = sorted({*tracked, *(f for f in EXTRA if (ROOT / f).exists())})
    missing = [f for f in EXTRA if not (ROOT / f).exists()]
    out = ROOT / "submission" / f"{NAME}.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for f in files:
            zf.write(ROOT / f, f"{NAME}/{f}")
    with zipfile.ZipFile(out) as zf:  # the brief asks to verify the uploaded archive; check it here first
        bad = zf.testzip()
    print(
        f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(files)} files, integrity: {'OK' if bad is None else bad})"
    )
    if missing:
        print(f"warning: not built yet: {', '.join(missing)}")


if __name__ == "__main__":
    main()
