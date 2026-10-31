"""Entry point named in the brief. Equivalent to ``uv run escape-room experiment [--provider NAME]``.

uv run python experiments/run_experiments.py                      # local Qwen2.5-1.5B-Instruct
uv run python experiments/run_experiments.py --provider gpt-4o-mini-avalai
"""

import sys

from escape_room.cli import app

if __name__ == "__main__":
    app(["experiment", *sys.argv[1:]])
