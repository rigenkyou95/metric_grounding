#!/bin/sh
# E1 foundation-model weights into weights/ (git-ignored), pinned Hugging Face revisions.
# Usage (Git Bash, repository root): sh scripts/download_e1_weights.sh
set -e
mkdir -p "$(dirname "$0")/../weights" && cd "$(dirname "$0")/../weights"
get() { mkdir -p "$1"; [ -s "$1/$3" ] || curl -sSfL --retry 4 -o "$1/$3.part" "https://huggingface.co/$2/resolve/$4/$3" && { [ -s "$1/$3" ] || mv "$1/$3.part" "$1/$3"; }; echo "done $1/$3"; }
get unidepth_v2_vitl14 lpiccinelli/unidepth-v2-vitl14 model.safetensors 52b349b514bd8b47642f67ac78cb7b5dc5c51dd9
get unidepth_v2_vitl14 lpiccinelli/unidepth-v2-vitl14 config.json 52b349b514bd8b47642f67ac78cb7b5dc5c51dd9
get moge2_vitl Ruicheng/moge-2-vitl model.pt 39c4d5e957afe587e04eec59dc2bcc3be5ecd968
get depth_pro apple/DepthPro depth_pro.pt ccd1350a774eb2248bcdfb3be430e38f1d3087ef
get dav2_metric_vkitti depth-anything/Depth-Anything-V2-Metric-VKITTI-Small depth_anything_v2_metric_vkitti_vits.pth c725b8589bdf6ab04072cab74c0467830db80d6d
get dav2_metric_vkitti depth-anything/Depth-Anything-V2-Metric-VKITTI-Base depth_anything_v2_metric_vkitti_vitb.pth e96fd0c8cedf1825a55b9c61309f754982948df0
get dav2_metric_vkitti depth-anything/Depth-Anything-V2-Metric-VKITTI-Large depth_anything_v2_metric_vkitti_vitl.pth 070e97e4b80e317ec1d03c19927304f4091a180b
sha256sum */*.safetensors */*.pt */*.pth */config.json > SHA256SUMS.txt
cat SHA256SUMS.txt
