#!/bin/sh
# E2-0 data (reproduction of arXiv 2611.20518 Table F.2 on KITTI), pinned sources.
# Usage (Git Bash): sh scripts/download_e2_0_data.sh [small|annotated]
#   small     : MoGe benchmark KITTI.zip + DIMED per-image KITTI results (HF, pinned revisions, SHA256 = Hub LFS oid)
#   annotated : official KITTI depth-completion annotated maps (data_depth_annotated.zip, 14,241,086,697 B)
# Target root: E2_DATA_ROOT (default E:/research/datasets; see configs/paths.yaml, e2_0 section).
set -e
ROOT=${E2_DATA_ROOT:-E:/research/datasets}
MOGE_REV=574610d77c0cc14d911a1ff46ec529ba934c8960     # Ruicheng/monocular-geometry-evaluation
DIMED_REV=4e0fb8cb6f5b54ff21c3d92fbbaa3e3c1471870c    # hljiang/DIMED
WHAT=${1:-small}

if [ "$WHAT" = small ]; then
  d="$ROOT/moge_eval"; mkdir -p "$d"
  [ -s "$d/KITTI.zip" ] || { curl -sSfL --retry 4 -C - -o "$d/KITTI.zip.part" \
      "https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation/resolve/$MOGE_REV/KITTI.zip" \
      && mv "$d/KITTI.zip.part" "$d/KITTI.zip"; }
  echo "598d2c9a722b8acefaad6eddb52dc4586678f5bec21de121587b8f5e62cb001a  $d/KITTI.zip" | sha256sum -c -

  d="$ROOT/dimed_results"; mkdir -p "$d"
  # every results/main/<run>/{KITTI.jsonl,results.json} at the pinned revision
  curl -sSfL "https://huggingface.co/api/datasets/hljiang/DIMED/tree/$DIMED_REV/results/main?recursive=true" -o "$d/tree_main.json"
  python -I -c "
import json,sys
for x in json.load(open(sys.argv[1])):
    p=x['path']
    if x.get('type')=='file' and (p.endswith('/KITTI.jsonl') or p.endswith('/results.json')):
        print(p, (x.get('lfs') or {}).get('oid') or x['oid'])
" "$d/tree_main.json" > "$d/files.txt"
  while read -r p oid; do
    mkdir -p "$d/$(dirname "$p")"
    [ -s "$d/$p" ] || curl -sSfL --retry 4 -o "$d/$p" "https://huggingface.co/datasets/hljiang/DIMED/resolve/$DIMED_REV/$p"
  done < "$d/files.txt"
  (cd "$d" && find results -type f | sort | xargs sha256sum > SHA256SUMS.txt)
  echo "dimed files: $(wc -l < "$d/files.txt")"
elif [ "$WHAT" = annotated ]; then
  d="$ROOT/kitti_depth_annotated"; mkdir -p "$d"
  [ -s "$d/data_depth_annotated.zip" ] || { curl -sSfL --retry 8 -C - -o "$d/data_depth_annotated.zip.part" \
      "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_depth_annotated.zip" \
      && mv "$d/data_depth_annotated.zip.part" "$d/data_depth_annotated.zip"; }
  test "$(stat -c %s "$d/data_depth_annotated.zip")" = 14241086697
  sha256sum "$d/data_depth_annotated.zip" | tee "$d/data_depth_annotated.zip.sha256"
fi
echo "all done $WHAT"
