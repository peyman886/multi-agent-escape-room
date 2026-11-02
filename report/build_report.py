"""Builds the technical report (report/report.html, and report/report.pdf when Microsoft Edge or Chrome is found).

    uv run python report/build_report.py

Every number in the report comes from experiments/results/<provider>/ (aggregate.json, episodes/*.json,
manifest.json); the two produce-critique-revise examples are taken from the logged episodes.
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from escape_room.oracle import best_routes

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
RESULTS = ROOT / "experiments" / "results"
LOCAL = "qwen3-4b-ollama"
SERIES = {"baseline": ("#3567b5", "Baseline"), "two_agent": ("#b07d2b", "دوعاملی")}
FONT_URL = "https://cdn.jsdelivr.net/npm/vazirmatn@33.0.3/fonts/webfonts/Vazirmatn-{weight}.woff2"


# ---------------------------------------------------------------------- data


def load_set(name: str) -> dict[str, Any] | None:
    folder = RESULTS / name
    if not (folder / "aggregate.json").exists():
        return None
    episodes = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted((folder / "episodes").glob("*.json"))
    ]
    episodes.sort(key=lambda e: (e["summary"]["pair"], e["summary"]["system"]))
    summaries = [e["summary"] for e in episodes]
    return {
        "name": name,
        "aggregate": json.loads((folder / "aggregate.json").read_text(encoding="utf-8")),
        "manifest": json.loads((folder / "manifest.json").read_text(encoding="utf-8")),
        "episodes": episodes,
        "summaries": summaries,
        "failures": failure_totals(summaries),
        "charts": {
            "reward": grouped_bars(summaries, "reward", "امتیاز اپیزود"),
            "actions_executed": grouped_bars(summaries, "actions_executed", "اقدام‌های اجراشده"),
            "tokens_total": grouped_bars(
                summaries, "tokens_total", "توکن مصرفی", fmt=lambda v: f"{v / 1000:.1f}k"
            ),
        },
    }


def evidence() -> list[dict[str, Any]]:
    """Episodes vs distinct trajectories per experiment: how many independent behaviours the numbers rest on."""
    sets = [
        ("ارزیابی نهایی (seedهای تازه)", RESULTS / LOCAL / "episodes"),
        ("جست‌وجوی شبکه‌ای (seedهای توسعه)", RESULTS / "tuning"),
        (
            "Ablation: Baseline با معیارهای Critic در پرامپت Producer",
            RESULTS / "ablation" / "producer-criteria" / "episodes",
        ),
    ]
    rows = []
    for label, folder in sets:
        groups: dict[str, list[dict[str, Any]]] = {}
        for path in sorted(folder.rglob("*.json")):
            episode = json.loads(path.read_text(encoding="utf-8"))
            if "history" in episode:
                groups.setdefault(episode["summary"]["system"], []).append(episode)
        for system, episodes in groups.items():
            rows.append(
                {
                    "experiment": label,
                    "system": system,
                    "episodes": len(episodes),
                    "distinct": len({tuple(t["action_text"] for t in e["history"]) for e in episodes}),
                    "escapes": sum(e["summary"]["reached_exit"] for e in episodes),
                    "reward": sum(e["summary"]["reward"] for e in episodes) / len(episodes),
                }
            )
    return rows


def load_tuning(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[int]]:
    """Grid-search rows (best first); the row whose settings were used for the reported runs is marked."""
    path = RESULTS / "tuning" / "tuning.json"
    if not path.exists():
        return [], []
    rows = json.loads(path.read_text(encoding="utf-8"))
    generation = config["generation"]
    for row in rows:
        row["chosen"] = all(generation.get(k) == row[k] for k in config["tuning"]["grid"])
    return rows, config["tuning"]["seeds"]


def failure_totals(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [
        ("invalid_structural", "خطای ساختاری JSON"),
        ("invalid_legality", "پیشنهاد غیرقانونی"),
        ("repeated_inspects", "inspect تکراری یک اتاق"),
        ("oscillations", "رفت‌وبرگشت A→B→A"),
        ("actions_fallback", "اقدام‌های اجراشده از Fallback"),
        ("critic_rejected_valid", "رد اقدام معتبر توسط Critic"),
        ("critic_approved_invalid", "تأیید اقدام نامعتبر توسط Critic"),
        ("critic_parse_errors", "خروجی ناخوانای Critic"),
    ]
    return [
        {
            "label": label,
            "key": key,
            "baseline": sum(s[key] for s in summaries if s["system"] == "baseline"),
            "two_agent": sum(s[key] for s in summaries if s["system"] == "two_agent"),
        }
        for key, label in rows
    ]


def find_examples(sets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Two complete cycles from the two-agent logs: a successful revision, then one that ended in the fallback
    (or, failing that, a Critic that rejected a valid action)."""

    def turns() -> list[tuple[dict[str, Any], dict[str, Any]]]:
        return [
            (ep, t)
            for s in sets
            for ep in s["episodes"]
            if ep["summary"]["system"] == "two_agent"
            for t in ep["history"]
        ]

    def rejected(t: dict[str, Any]) -> bool:
        return any(c["kind"] == "critique" and not c["approved"] for c in t["cycle"])

    picks: list[dict[str, Any]] = []
    for kind, test in (
        ("revision", lambda t: t["source"] == "revision" and rejected(t)),
        ("fallback", lambda t: t["source"] == "fallback" and rejected(t)),
        (
            "over_rejection",
            lambda t: (
                any(c["kind"] == "critique" and not c["approved"] for c in t["cycle"])
                and any(c["kind"] == "validation" and c["valid"] for c in t["cycle"])
            ),
        ),
    ):
        if len(picks) == 2:
            break
        for ep, turn in turns():
            if test(turn) and all(p["turn"] is not turn for p in picks):
                picks.append({"kind": kind, "turn": turn, "summary": ep["summary"]})
                break
    return picks


# ---------------------------------------------------------------------- charts (inline SVG)


def grouped_bars(summaries: list[dict[str, Any]], metric: str, title: str, fmt=lambda v: f"{v:g}") -> str:
    pairs = sorted({s["pair"] for s in summaries})
    values = {(s["pair"], s["system"]): float(s[metric]) for s in summaries}
    top = max([*values.values(), 1.0])
    lo = min(0.0, *values.values())
    w, h, left, bottom, top_pad = 460, 230, 44, 34, 22
    plot_h = h - bottom - top_pad
    group_w = (w - left - 10) / len(pairs)
    bar_w = min(26.0, group_w / 3)

    def y(v: float) -> float:
        return top_pad + plot_h * (1 - (v - lo) / (top - lo))

    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{title}" class="chart" direction="ltr">']
    for frac in (0, 0.5, 1):
        v = lo + (top - lo) * frac
        parts.append(
            f'<line x1="{left}" x2="{w - 6}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#e1e5df" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end" class="tick">{fmt(round(v, 1))}</text>'
        )
    for i, pair in enumerate(pairs):
        gx = left + i * group_w + group_w / 2
        for j, system in enumerate(("baseline", "two_agent")):
            v = values.get((pair, system))
            if v is None:
                continue
            colour, label = SERIES[system]
            x = gx + (j - 1) * (bar_w + 2) + 1
            y0, y1 = sorted((y(v), y(max(lo, 0.0))))
            parts.append(
                f'<rect x="{x:.1f}" y="{y0:.1f}" width="{bar_w:.1f}" height="{max(y1 - y0, 1):.1f}" rx="3" fill="{colour}">'
                f"<title>جفت {pair} — {label}: {fmt(v)}</title></rect>"
            )
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{(y1 + 11) if v < 0 else (y0 - 4):.1f}" text-anchor="middle" class="val">{fmt(v)}</text>'
            )
        parts.append(f'<text x="{gx:.1f}" y="{h - 12}" text-anchor="middle" class="tick">p{pair}</text>')
    parts.append(
        f'<line x1="{left}" x2="{w - 6}" y1="{y(max(lo, 0.0)):.1f}" y2="{y(max(lo, 0.0)):.1f}" stroke="#9aa39a"/>'
    )
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------- fonts and PDF


def font_face(weight: str, css_weight: int) -> str:
    cache = REPORT / ".fonts" / f"Vazirmatn-{weight}.woff2"
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(FONT_URL.format(weight=weight), timeout=60) as r:
            cache.write_bytes(r.read())
    data = base64.b64encode(cache.read_bytes()).decode()
    return (
        f"@font-face{{font-family:Vazirmatn;font-weight:{css_weight};font-display:swap;"
        f"src:url(data:font/woff2;base64,{data}) format('woff2');}}"
    )


def print_pdf(html: Path, pdf: Path) -> bool:
    candidates = [
        shutil.which("msedge"),
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    browser = next((c for c in candidates if c and Path(c).exists()), None)
    if browser is None:
        return False
    subprocess.run(
        [
            browser,
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf}",
            html.as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=180,
    )
    return pdf.exists()


# ---------------------------------------------------------------------- main


def main() -> None:
    local = load_set(LOCAL)
    if local is None:
        raise SystemExit(f"no finished results under experiments/results/{LOCAL}")
    tuning, tuning_seeds = load_tuning(local["manifest"]["config"])
    env = Environment(loader=FileSystemLoader(REPORT), autoescape=select_autoescape(["html", "j2"]))
    env.filters["num"] = lambda v, d=1: f"{v:,.{d}f}" if isinstance(v, float) else f"{v:,}"
    env.filters["pretty"] = lambda v: json.dumps(v, ensure_ascii=False)
    html = env.get_template("template.html.j2").render(
        local=local,
        tuning=tuning,
        tuning_seeds=tuning_seeds,
        evidence=evidence(),
        examples=find_examples([local]),
        routes=best_routes(),
        series=SERIES,
        fonts=font_face("Regular", 400) + font_face("Bold", 700) + font_face("Black", 900),
    )
    out = REPORT / "report.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out}")
    if print_pdf(out, REPORT / "report.pdf"):
        print(f"wrote {REPORT / 'report.pdf'}")


if __name__ == "__main__":
    main()
