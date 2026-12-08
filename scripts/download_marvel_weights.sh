#!/usr/bin/env bash
# Downloads the MIT-licensed pretrained MARVEL PolicyNet checkpoint from marmotlab/MARVEL.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET_DIR="${REPO_ROOT}/src/colony_worker/models"
TARGET_FILE="${TARGET_DIR}/marvel_checkpoint.pth"
WEIGHTS_URL="https://github.com/marmotlab/MARVEL/raw/main/load_model/MARVEL/checkpoint.pth"

mkdir -p "${TARGET_DIR}"

if [ -s "${TARGET_FILE}" ]; then
    echo "MARVEL checkpoint already exists: ${TARGET_FILE} ($(du -h "${TARGET_FILE}" | cut -f1))"
    exit 0
fi

echo "Downloading MARVEL pretrained weights from ${WEIGHTS_URL}..."
curl -fsSL "${WEIGHTS_URL}" -o "${TARGET_FILE}.tmp"
mv "${TARGET_FILE}.tmp" "${TARGET_FILE}"
echo "Saved MARVEL checkpoint to ${TARGET_FILE} ($(du -h "${TARGET_FILE}" | cut -f1))"
