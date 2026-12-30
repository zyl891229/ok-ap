#!/bin/zsh
set -eu
cd -- "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
# Keep the local macOS framework installed in this checkout's virtual environment.
exec uv run --no-sync python main.py "$@"
