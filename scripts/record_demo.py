"""Records demo.mp4: overview → a live two-agent episode on the local GPU → replays of both systems → results.

Needs the API (``uv run escape-room serve``) and the web app (``pnpm --dir web dev``) running first.

    uv run --with playwright==1.55.0 --with imageio-ffmpeg python scripts/record_demo.py
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import Page, sync_playwright

BASE = "http://localhost:3000"
OUT = Path(__file__).resolve().parents[1] / "demo.mp4"
SIZE = {"width": 1440, "height": 900}


def scroll(page: Page, pixels: int, steps: int = 6, pause_ms: int = 700) -> None:
    for _ in range(steps):
        page.mouse.wheel(0, pixels / steps)
        page.wait_for_timeout(pause_ms)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(viewport=SIZE, record_video_dir=tmp, record_video_size=SIZE)
        page = context.new_page()

        page.goto(BASE)
        page.wait_for_timeout(4500)
        scroll(page, 1100)
        page.wait_for_timeout(1500)

        page.goto(f"{BASE}/play")
        page.wait_for_selector("select")
        page.wait_for_timeout(2000)
        page.locator("select").nth(0).select_option("two_agent")
        page.locator("select").nth(1).select_option("qwen3-4b-ollama")
        page.locator("input[type=number]").fill("7")
        page.get_by_role("button", name="اجرای اپیزود").click()
        page.wait_for_selector("text=پایان اپیزود", timeout=15 * 60 * 1000)
        page.wait_for_timeout(5000)

        page.goto(f"{BASE}/episodes")
        page.wait_for_timeout(2500)
        for run, seconds in (("p1-baseline-s7", 12), ("p1-two_agent-s7", 17)):
            page.goto(f"{BASE}/episodes/qwen3-4b-ollama/{run}")
            page.wait_for_selector("text=پخش از ابتدا")
            page.get_by_role("button", name="پخش از ابتدا").click()
            page.wait_for_timeout(seconds * 1000)

        page.goto(f"{BASE}/results")
        page.wait_for_timeout(3000)
        scroll(page, 1800, steps=9)
        page.wait_for_timeout(2000)

        video = page.video
        context.close()  # finalises the recording
        browser.close()
        assert video is not None
        webm = Path(video.path())
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-i",
                str(webm),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "26",
                "-preset",
                "veryfast",
                str(OUT),
            ],
            check=True,
            capture_output=True,
        )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
