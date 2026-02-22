set -e
#先行モデル用　フォルダごと推論

# --- 設定：ディレクトリの定義 ---
BASE_DIR=$(pwd)
DATASET_DIR="/mnt/sda1/dnr_v2/"
INTERM_DIR="$BASE_DIR/1_output" # 1段階目の出力ディレクトリ
OUTPUT_DIR="$BASE_DIR/2_output" # 2段階目の出力ディレクトリ
FINAL_DIR="$BASE_DIR/3_final_ensemble" # 最終出力ディレクトリ

echo "=========================================="
echo "inference.shパイプラインを開始します"
echo "=========================================="
<< COMMENTOUT
# ---------------------------------------------------------
# Step 2: 2段階目の処理 (複数のモデルで推論)
# 入力元が「1段階目の出力先 ($INTERM_DIR)」になる点に注意
# ---------------------------------------------------------
docker run --rm --gpus all \
  -v "$DATASET_DIR":/input \
  -v "$INTERM_DIR":/output \
  -v "$BASE_DIR/../VocalRemover":/workspace \
  65839903f387 \
  python /workspace/test8.py \
  --input /input/mix \
  --output1 /input/senkou/tt/VR_Kim/dialogue \
  --output2 /output/cv100/VR_Kim/others \
  --model kim

echo "[Step 1] kim完了しました。"

echo "=========================================="

echo "[Step 2] 2段階目: モデルHQ2を実行中..."
docker run --rm --gpus all \
  -v "$DATASET_DIR":/input \
  -v "$INTERM_DIR":/output \
  -v "$BASE_DIR/../VocalRemover":/workspace \
  65839903f387 \
  python /workspace/test8.py \
  --input /input/mix \
  --output1 /input/senkou/tt/VR_HQ2/dialogue \
  --output2 /input/senkou/tt/VR_HQ2/others \
  --model hq

echo "[Step 1] HQ2完了しました。"
echo "=========================================="
COMMENTOUT

echo "[Step 1] 2段階目: モデルHTDemucsを実行中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR":/basedir \
  -v "$DATASET_DIR":/input \
  -v "$INTERM_DIR":/output \
  -v "$BASE_DIR/../MVSEP-CDX23-Cinematic-Sound-Demixing":/workspace \
  4cc1f4657c1e \
  python /workspace/inferencetest.py \
  --input_audio /input/senkou/tt/ensemble/others \
  --output_folder /input/senkou/tt/ensemble \
  --high_quality

echo "[Step 1] htdemucsしました."