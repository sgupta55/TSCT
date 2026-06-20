#!/usr/bin/env bash
# Download Sleep-EDF Expanded Database from PhysioNet.
# Usage: bash download_sleep_edf.sh [destination_dir]
set -euo pipefail

DEST="${1:-./data/sleep_edf}"
mkdir -p "$DEST"
echo "Downloading Sleep-EDF Expanded to $DEST ..."

wget -r -N -c -np \
    https://physionet.org/files/sleep-edfx/1.0.0/ \
    -P "$DEST" \
    --accept '*.edf' \
    --reject 'index.html*' \
    --no-host-directories \
    --cut-dirs=3

echo "Done. Data in $DEST"
