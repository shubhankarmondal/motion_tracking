#!/usr/bin/env bash
# Download + extract the 5 compliance dataset groups (current format) into ./dataset/.
# Run from anywhere ON A NODE WITH INTERNET (Easley login node): bash part2/fetch_dataset.sh
# Requires uv + gdown (uv run pip install gdown).
set -uo pipefail
cd "$(dirname "$0")/.."          # repo root
mkdir -p dataset/_tars
declare -A IDS=(
  [lafan_all]=1yiOmRxMMQ7UkqSo-RW8SYUR2u99aoYji
  [amass_all]=1irNSf4vcHDzMHsPVPZKm9qTuocKIvvzR
  [100style]=1a8DuEpvUPSaGKMNHwTCovEoA9ozUiZkh
  [amass_hard]=14xDwyrSDUDZnz-0_Os6dxt6frqpPhOwi
  [real_vr]=1AbKPFPaPX06x2EoLs7fwzPE0mDi5Npc0
)
for g in lafan_all amass_all 100style amass_hard real_vr; do
  if [ -f "dataset/$g/meta_motion.json" ]; then echo "[$g] present, skip"; continue; fi
  echo "[$g] downloading..."
  uv run gdown "${IDS[$g]}" -O "dataset/_tars/$g.tar" || { echo "[$g] DOWNLOAD FAILED"; continue; }
  tar xf "dataset/_tars/$g.tar" -C dataset/ && echo "[$g] extracted"
done
echo "ALL DONE"; du -sh dataset/*/ 2>/dev/null
