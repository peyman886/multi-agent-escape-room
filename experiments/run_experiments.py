"""Entry point named in the brief. Equivalent to ``uv run escape-room experiment [--provider NAME]``.

uv run python experiments/run_experiments.py                      # local Qwen3-4B-Instruct-2507 (Ollama)
uv run python experiments/run_experiments.py --seeds 7,17          # a subset of the pair seeds
"""

import sys

from escape_room.cli import app

if __name__ == "__main__":
    app(["experiment", *sys.argv[1:]])
