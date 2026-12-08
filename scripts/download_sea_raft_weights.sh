#!/bin/sh
# SEA-RAFT weights into weights/sea_raft/ (git-ignored), pinned Hugging Face revisions (D-A2).
# MemorySlices is the Hugging Face account of the first author (Yihan Wang); the upstream
# README (princeton-vl/SEA-RAFT) links these repositories.
# Usage (Git Bash, repository root): sh scripts/download_sea_raft_weights.sh
set -e
mkdir -p "$(dirname "$0")/../weights" && cd "$(dirname "$0")/../weights"
get() { mkdir -p "$1"; [ -s "$1/$3" ] || curl -sSfL --retry 4 -o "$1/$3.part" "https://huggingface.co/$2/resolve/$4/$3" && { [ -s "$1/$3" ] || mv "$1/$3.part" "$1/$3"; }; echo "done $1/$3"; }
# primary: TartanAir -> FlyingChairs -> FlyingThings3D, no KITTI in training
get sea_raft/Tartan-C-T432x960-M MemorySlices/Tartan-C-T432x960-M model.safetensors 0ab5da9ac5e6b9c174f420b876ae3d85449c07dd
# secondary row only: + Things/Sintel/KITTI/HD1K mixture, then KITTI-2015 fine-tuning
get sea_raft/Tartan-C-T-TSKH-kitti432x960-M MemorySlices/Tartan-C-T-TSKH-kitti432x960-M model.safetensors 695dd3938858641b87d85b87d2e478004b4bdbbc
sha256sum sea_raft/*/model.safetensors > sea_raft/SHA256SUMS.txt
cat sea_raft/SHA256SUMS.txt
