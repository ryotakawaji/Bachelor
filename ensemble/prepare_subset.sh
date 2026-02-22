#!/bin/bash

# === 設定エリア ===
BASE_DIR=$(pwd)
DATASET_DIR="/mnt/sda1/dnr_v2/tt"
# コピー元のディレクトリ (推論済みの全データ)
SRC_MODEL_A="$BASE_DIR/1_output/VR_Kim"
SRC_MODEL_B="$BASE_DIR/1_output/VR_HQ2"
# 正解データのディレクトリ (Ground Truth)
SRC_REF="dataset/reference/vocal" 
# ※正解データも「001.wav」のようにIDが一致している前提です

# コピー先のディレクトリ (作業場)
DEST_ROOT="$BASE_DIR/1_output/subset_data"
# コピーするファイル数
COUNT=20
# =================

echo "サブセット作成を開始します (対象: $COUNT ファイル)..."

# ディレクトリ作成
mkdir -p "$DEST_ROOT/model_A"
mkdir -p "$DEST_ROOT/model_B"
mkdir -p "$DEST_ROOT/reference"

# Model Aからファイルリストを取得して先頭20個を取り出す
files=$(ls "$SRC_MODEL_A" | sort | head -n $COUNT)

for f in $files; do
    echo "Copying: $f"
    
    # 1. Model A をコピー
    cp "$SRC_MODEL_A/$f" "$DEST_ROOT/model_A/"
    
    # 2. Model B をコピー
    if [ -f "$SRC_MODEL_B/$f" ]; then
        cp "$SRC_MODEL_B/$f" "$DEST_ROOT/model_B/"
    else
        echo "Warning: $f が Model B にありません"
    fi

    # 3. 正解データ (Reference) をコピー
    if [ -f "$SRC_REF/$f" ]; then
        cp "$SRC_REF/$f" "$DEST_ROOT/reference/"
    else
        echo "Warning: $f の正解データがありません"
    fi
done

echo "準備完了: $DEST_ROOT にデータを配置しました。"