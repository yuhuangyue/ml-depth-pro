#!/usr/bin/env bash
set -euo pipefail

# -------------------------
# 配置（按需修改）
# -------------------------
LOCAL_BASE="/mnt/fillipo/yaowei/svpp_segmentation_data"   # 本地含 bilibili_* 的根目录（你的电脑）
REMOTE_USER="yuhuangyue"
REMOTE_HOST="10.2.32.204"
REMOTE_BASE="/share/generalvision/yuhuangyue/svpp/svpp_segmentation_data"  # 目标远程根目录


rsync -av --progress \
    --relative \
    --ignore-existing \
    ${LOCAL_BASE}/bilibili_multishot_5/**/output \
    ${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_BASE}