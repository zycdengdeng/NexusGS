#!/usr/bin/env bash
# Set up FlowFormer++ for generating NexusGS optical-flow priors.
# Clones into a sibling dir of NexusGS and installs deps into the `nexus` env.
# Usage: bash scripts/setup_flow.sh
set -e

PROXY="https://ghfast.top/"
FFPP_URL="${PROXY}https://github.com/XiaoyuShi97/FlowFormerPlusPlus.git"
DEST="$(cd "$(dirname "$0")/.." && pwd)/../FlowFormerPlusPlus"

echo "[1/3] clone FlowFormer++ -> $DEST"
if [ -d "$DEST/.git" ]; then
    echo "  already cloned, skipping"
else
    git clone "$FFPP_URL" "$DEST"
fi

echo "[2/3] activate nexus env + install FFPP deps"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nexus
# FFPP needs these on top of what NexusGS already installed (timm/opencv/scipy present)
pip install einops yacs loguru

echo "[3/3] inspect FFPP inference API (paste this output back)"
echo "----- top-level files -----"
ls "$DEST"
echo "----- inference entry (visualize_flow.py / evaluate*.py) -----"
ls "$DEST"/*.py 2>/dev/null
echo "----- configs -----"
ls "$DEST/configs" 2>/dev/null
echo "----- core/FlowFormer -----"
ls "$DEST/core/FlowFormer" 2>/dev/null || ls "$DEST/core" 2>/dev/null
echo "----- grep build_flowformer / get_cfg / InputPadder usage -----"
grep -rn "build_flowformer\|get_cfg\|InputPadder\|load_state_dict\|cfg.model" "$DEST"/*.py 2>/dev/null | head -30

echo ""
echo "DONE clone+deps. Weights still needed (next step)."
echo "FFPP checkpoints (sintel.pth / things.pth) are on Google Drive per its README."
echo "Tell me if this server can reach Google Drive; otherwise we'll arrange the .pth manually."
