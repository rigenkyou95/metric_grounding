#!/usr/bin/env bash
# Download the KITTI raw drives (and calibration) of the Eigen test split that are not on
# this machine, extract them into the KITTI raw root, and delete each zip after a
# successful integrity test and extraction. Decision D1 (docs/decisions.md); sizes were
# checked by HEAD requests before download (74.9 GB in total, 2026-12-04).
#
# Usage: bash scripts/download_eigen_test_drives.sh "<kitti_raw_root>" <log_dir>
# The URL list is the subset of monodepth2's splits/kitti_archives_to_download.txt needed
# for splits/eigen/test_files.txt. Existing files are never overwritten (unzip -n).
# A record line (name, bytes, sha256) is appended to <log_dir>/downloads.tsv per archive.
set -euo pipefail

RAW_ROOT="$1"
LOG_DIR="$2"
BASE="https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
STAGE="$RAW_ROOT/../_download_staging"
mkdir -p "$STAGE" "$LOG_DIR"

ARCHIVES=(
  2011_09_28_calib 2011_09_29_calib 2011_09_30_calib 2011_10_03_calib
  2011_09_26_drive_0002 2011_09_26_drive_0013 2011_09_26_drive_0020 2011_09_26_drive_0023
  2011_09_26_drive_0027 2011_09_26_drive_0029 2011_09_26_drive_0036 2011_09_26_drive_0046
  2011_09_26_drive_0048 2011_09_26_drive_0052 2011_09_26_drive_0056 2011_09_26_drive_0059
  2011_09_26_drive_0064 2011_09_26_drive_0084 2011_09_26_drive_0086 2011_09_26_drive_0093
  2011_09_26_drive_0096 2011_09_26_drive_0101 2011_09_26_drive_0106 2011_09_26_drive_0117
  2011_09_28_drive_0002 2011_09_29_drive_0071 2011_09_30_drive_0016 2011_09_30_drive_0018
  2011_09_30_drive_0027 2011_10_03_drive_0027 2011_10_03_drive_0047
)

for a in "${ARCHIVES[@]}"; do
  if [[ "$a" == *_calib ]]; then
    url="$BASE/$a.zip"; zip="$STAGE/$a.zip"; marker="$RAW_ROOT/${a%_calib}/calib_cam_to_cam.txt"
  else
    url="$BASE/$a/${a}_sync.zip"; zip="$STAGE/${a}_sync.zip"
    marker="$RAW_ROOT/${a:0:10}/${a}_sync/.extracted_ok"
  fi
  if [[ -e "$marker" ]]; then echo "skip $a (already extracted)"; continue; fi
  expected=$(curl -sIL --max-time 60 "$url" | tr -d '\r' \
             | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
  echo "$(date '+%F %T') download $a ($expected bytes)"
  for attempt in 1 2 3 4 5; do
    if curl -fL --retry 5 --retry-delay 10 -C - -o "$zip" "$url"; then break; fi
    echo "attempt $attempt failed"; sleep $((attempt * 20))
  done
  actual=$(stat -c %s "$zip")
  [[ "$actual" == "$expected" ]] || { echo "size mismatch $a: $actual != $expected"; exit 1; }
  unzip -tq "$zip"
  sha=$(sha256sum "$zip" | cut -d' ' -f1)
  unzip -nq "$zip" -d "$RAW_ROOT"
  printf '%s\t%s\t%s\t%s\n' "$a" "$actual" "$sha" "$(date '+%F %T')" >> "$LOG_DIR/downloads.tsv"
  [[ "$a" == *_calib ]] || touch "$marker"
  rm -f "$zip"
done
rmdir "$STAGE" 2>/dev/null || true
echo "ALL_DONE"
