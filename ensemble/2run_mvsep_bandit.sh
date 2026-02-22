set -e

# --- 設定：ディレクトリの定義 ---
BASE_DIR=$(pwd)
DATASET_DIR="/mnt/sda1/dnr_v2/tt"
INTERM_DIR="$BASE_DIR/1_output" # 1段階目の出力ディレクトリ
OUTPUT_DIR="$BASE_DIR/2_output" # 2段階目の出力ディレクトリ
FINAL_DIR="$BASE_DIR/3_final_ensemble" # 最終出力ディレクトリ

echo "=========================================="
echo "cv100データ研究パイプラインを開始します"
echo "=========================================="

# ---------------------------------------------------------
# Step 2: 2段階目の処理 (複数のモデルで推論)
# 入力元が「1段階目の出力先 ($INTERM_DIR)」になる点に注意
# ---------------------------------------------------------
echo "[Step 1] 2段階目: モデルHTDemucsを実行中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$INTERM_DIR":/input \
  -v "$OUTPUT_DIR":/output \
  -v "$BASE_DIR/../MVSEP-CDX23-Cinematic-Sound-Demixing":/workspace \
  4cc1f4657c1e \
  python /workspace/inferencetest.py \
  --input_audio /input/cv100/ensemble_Rof15HT85 \
  --output_folder /output/cv100/MVSEP_HTDemucs \
  --high_quality

echo "[Step 1] 完了しました."

echo "=========================================="

echo "[Step 2] 2段階目: モデルBanditを実行中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$INTERM_DIR":/input \
  -v "$OUTPUT_DIR":/output \
  -v "$BASE_DIR/../Bandit/bandit":/workspace \
  da5743c51010 \
  python /workspace/inference_folder.py \
  --file_path input/cv100/ensemble_Rof15HT85 \
  --output_dir output/cv100/Bandit

echo "[Step 2] 完了しました。"