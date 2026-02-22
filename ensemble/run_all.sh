set -e

# --- 設定：ディレクトリの定義 ---
BASE_DIR=$(pwd)
DATASET_DIR="$BASE_DIR/0_data"
INTERM_DIR="$BASE_DIR/1_output" # 1段階目の出力ディレクトリ
OUTPUT_DIR="$BASE_DIR/2_output" # 2段階目の出力ディレクトリ
FINAL_DIR="$BASE_DIR/3_final_ensemble" # 最終出力ディレクトリ

echo "=========================================="
echo "研究パイプラインを開始します"
echo "=========================================="

# ---------------------------------------------------------
# Step 1: 1段階目の処理 (特定モデルでの下処理)
# ---------------------------------------------------------
<< COMMENTOUT
echo "[Step 1_1] VR_Kimモデルを実行中..."

docker run --rm --gpus all \
  -v "$DATASET_DIR":/input \
  -v "$INTERM_DIR":/output \
  -v "$BASE_DIR/../VocalRemover":/workspace \
  3ae1b9872afd \
  python workspace/test6.py \
  --input /input/IWtrailer.wav \
  --output /output/VR_Kim \
  --type all \
  --model kim

echo "[Step 1_2] VR_HQ2モデルを実行中..."

docker run --rm --gpus all \
  -v "$DATASET_DIR":/input \
  -v "$INTERM_DIR":/output \
  -v "$BASE_DIR/../VocalRemover":/workspace \
  3ae1b9872afd \
  python workspace/test6.py \
  --input /input/IWtrailer.wav \
  --output /output/VR_HQ2 \
  --type all --model hq

echo "[Step 1] 完了しました。"

COMMENTOUT
# ---------------------------------------------------------
# Step 2: 2段階目の処理 (複数のモデルで推論)
# 入力元が「1段階目の出力先 ($INTERM_DIR)」になる点に注意
# ---------------------------------------------------------
echo "[Step 2] 2段階目: モデルHTDemucsを実行中..."

docker run -it --rm --gpus all \
  -v "$INTERM_DIR":/input \
  -v "$OUTPUT_DIR":/output \
  -v "$BASE_DIR/../MVSEP-CDX23-Cinematic-Sound-Demixing":/workspace \
  4cc1f4657c1e \
  python /workspace/inferencetest.py \
  --input_audio /input/ensemble_Rof15HT85 \
  --output_folder /output/MVSEP_HTDemucs \
  --high_quality


docker run -it --rm --gpus all \
  -v "$INTERM_DIR":/input \
  -v "$OUTPUT_DIR":/output \
  -v "$BASE_DIR/../Bandit":/workspace \
  da5743c51010 \
  python workspace/inference_folder.py \
  --file_path=/input/ensemble_Rof15HT85 \
  --output_dir=/output/Bandit
echo "[Step 2] 完了しました。"