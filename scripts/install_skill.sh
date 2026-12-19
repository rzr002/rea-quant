#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${HOME}/.local/share/rea-quant/venv"

echo "[rea-quant] Installing from: ${REPO_ROOT}"

# Avoid editable installs when invoked from temporary plugin cache directories
INSTALL_FLAG="-e"
case "${REPO_ROOT}" in
  */plugins/cache/*|*/plugins/marketplaces/*|*/.tmp/marketplaces/*)
    INSTALL_FLAG=""
    ;;
esac

if command -v uv >/dev/null 2>&1; then
  echo "[rea-quant] Using uv tool install..."
  if [ -n "${INSTALL_FLAG}" ]; then
    uv tool install --force -e "${REPO_ROOT}"
  else
    uv tool install --force "${REPO_ROOT}"
  fi
  echo "[rea-quant] Installed via uv. Verify with: rea-quant --help"
  exit 0
fi

if command -v pipx >/dev/null 2>&1; then
  echo "[rea-quant] Using pipx..."
  if [ -n "${INSTALL_FLAG}" ]; then
    pipx install --force -e "${REPO_ROOT}"
  else
    pipx install --force "${REPO_ROOT}"
  fi
  echo "[rea-quant] Installed via pipx. Verify with: rea-quant --help"
  exit 0
fi

echo "[rea-quant] Creating isolated venv at ${VENV_DIR}..."
python3 -m venv "${VENV_DIR}"
"${VENV_DIR}/bin/pip" install --upgrade pip >/dev/null
if [ -n "${INSTALL_FLAG}" ]; then
  "${VENV_DIR}/bin/pip" install -e "${REPO_ROOT}"
else
  "${VENV_DIR}/bin/pip" install "${REPO_ROOT}"
fi

mkdir -p "${HOME}/.local/bin"
ln -sf "${VENV_DIR}/bin/rea-quant" "${HOME}/.local/bin/rea-quant"
echo "[rea-quant] Installed to ${HOME}/.local/bin/rea-quant"
echo "[rea-quant] Ensure ~/.local/bin is in your PATH, then run: rea-quant --help"
