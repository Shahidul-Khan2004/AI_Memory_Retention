#!/usr/bin/env bash
# Install only into the research area; never update the upstream lockfile.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
UPSTREAM="$ROOT/upstream/LAMP"
COMMIT=69f6eb53316ef19296fce4fd25e0a57cb128c231
UV_BIN=${UV_BIN:-uv}
if [[ ! -d "$UPSTREAM/.git" ]]; then
  git clone https://github.com/FabriDeCastelli/LAMP.git "$UPSTREAM"
  git -C "$UPSTREAM" checkout --detach "$COMMIT"
fi
[[ $(git -C "$UPSTREAM" rev-parse HEAD) == "$COMMIT" ]] || {
  echo "Unexpected upstream commit; refusing to change an existing checkout." >&2; exit 1;
}
[[ -z $(git -C "$UPSTREAM" status --porcelain --untracked-files=no) ]] || {
  echo "Upstream has tracked modifications; refusing to proceed." >&2; exit 1;
}
export UV_PROJECT_ENVIRONMENT="$ROOT/research/.venv"
export UV_PYTHON_INSTALL_DIR="$ROOT/research/.python-runtime"
export UV_CACHE_DIR="$ROOT/research/.uv-cache"
"$UV_BIN" sync --frozen --extra cpu --project "$UPSTREAM"
