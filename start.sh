#!/usr/bin/env bash
# 1-command start: runs the baseline on a made-up survey of 2,000 rows.
# Needs uv (https://docs.astral.sh/uv/), which fetches Python and the pinned packages itself.
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
exec uv run --quiet --no-project --python 3.12 --with-requirements requirements-baseline.txt python demo.py
