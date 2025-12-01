#!/usr/bin/env bash
set -euo pipefail

# Simple helper to create/refresh a local virtual environment for this project.

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

if [ ! -d "${VENV_DIR}" ]; then
  echo "Creating virtual environment at ${VENV_DIR} using ${PYTHON_BIN}..."
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

echo "Activating ${VENV_DIR}..."
# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"

echo "Installing dependencies from requirements.txt..."
pip install --upgrade pip
pip install -r requirements.txt

echo "Virtual environment ready. To use it later, run:"
echo "  source ${VENV_DIR}/bin/activate"
