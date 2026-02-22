set -e

# --- 設定：ディレクトリの定義 ---
BASE_DIR=$(pwd)
DATASET_DIR="/mnt/sda1/dnr_v2"
INTERM_DIR="$BASE_DIR/1_output" # 1段階目の出力ディレクトリ
OUTPUT_DIR="$BASE_DIR/2_output" # 2段階目の出力ディレクトリ
FINAL_DIR="$BASE_DIR/3_final_ensemble" # 最終出力ディレクトリ

echo "=========================================="
echo "sdr_without_sfwrite.shパイプラインを開始します"
echo "=========================================="
echo "アンサンブル後のSDR計算を開始します"
echo "=========================================="

# ---------------------------------------------------------
# Step 2: 2段階目の処理 (複数のモデルで推論)
# 入力元が「1段階目の出力先 ($INTERM_DIR)」になる点に注意
# ---------------------------------------------------------
echo "[Step 1] dialogue.wav用ウエイトで実行中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$DATASET_DIR":/data \
  -v "$INTERM_DIR":/input \
  -v "$BASE_DIR"/:/workspace \
  4cc1f4657c1e \
  python /workspace/sdr_without_sfwrite.py \
  --modela /workspace/1_output/tt973/VR_Roformer/dialogue \
  --modelb /workspace/1_output/tt973/MVSEP_HTDemucs/dialogue \
  --testdata /data/tt/speech \
  --weight1 0.15 \
  --weight2 0.85 \
  
echo "dialogue 計測テスト終了"
#echo "[Step 1] music.wav用ウエイト完了しました."

echo "[Step 1] dialogue.wav用ウエイトで実行中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$DATASET_DIR":/data \
  -v "$INTERM_DIR":/input \
  -v "$BASE_DIR"/:/workspace \
  4cc1f4657c1e \
  python /workspace/sdr_without_sfwrite.py \
  --modela /workspace/2_output/tt973/Bandit/music \
  --modelb /workspace/2_output/tt973/MVSEP_HTDemucs/music \
  --testdata /data/tt/music \
  --weight1 0.76 \
  --weight2 0.24 \
  
echo "music 計測テスト終了"
#echo "[Step 1] music.wav用ウエイト完了しました."


echo "=========================================="

echo "=========================================="

echo "[Step 2] sfx.wav用ウエイトで実行中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$DATASET_DIR":/data \
  -v "$OUTPUT_DIR":/input \
  -v "$BASE_DIR"/:/workspace \
  4cc1f4657c1e \
  python /workspace/sdr_without_sfwrite.py \
  --modela /workspace/2_output/tt973/Bandit/effects \
  --modelb /workspace/2_output/tt973/MVSEP_HTDemucs/effect \
  --testdata /data/tt/sfx \
  --weight1 0.80 \
  --weight2 0.20 \

echo "[Step 2] sfx.wav用ウエイト完了しました."
