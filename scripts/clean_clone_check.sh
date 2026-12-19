#!/usr/bin/env bash
# Clone the committed HEAD into a temporary folder and check what a new reader can run quickly:
# locked install, tests, a recorded race and its exact replay, the memory validation (compared with
# the committed result), and the experiment pipeline end to end at toy size (a two-iteration PPO run,
# evaluated on two test races). The full experiment takes hours and is not repeated here.
# Nothing outside the temporary folder is touched, except uv's package cache and ~/.cache/frostline.
set -euo pipefail
src="$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel)"
dir="$(mktemp -d -t frostline-clone-XXXXXX)"
trap 'rm -rf "$dir"' EXIT
git clone --quiet "$src" "$dir/frostline"
cd "$dir/frostline"
echo "== clean clone of $(git rev-parse --short HEAD) in $dir"
step() { echo; echo "== $*"; "$@"; }
step uv sync --locked --quiet
step uv run pytest -q
step uv run frostline run --driver pursuit --scenario shift --seed 41 --record runs/base
step uv run frostline replay runs/base --verify-only
step uv run python scripts/validate_memory.py
step uv run python scripts/study.py train base --variants on --seeds 0 --iterations 2
step uv run python scripts/study.py evaluate base --seeds 0 --test-seeds 2
echo
echo "== memory validation identical to the committed one?"
ignore=(-I '"git": ' -I 'Git [0-9a-f]+(-dirty)?\.')
if git diff --quiet "${ignore[@]}" -- docs/results; then echo "yes"; else git diff --stat -- docs/results; exit 1; fi
