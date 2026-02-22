set -e

# --- 設定：ディレクトリの定義 ---
BASE_DIR=$(pwd)
DATASET_DIR="/mnt/sda1/dnr_v2"
INTERM_DIR="$BASE_DIR/1_output" # 1段階目の出力ディレクトリ

echo "=========================================="
#echo "ttデータ処理の973music&effect処理を開始します"
echo "先行モデル用データ処理の973dialogue処理を開始します"
echo "=========================================="
echo "[Step 1] 1段階目: モデルkimを実行中..."

#docker run -it --rm --gpus all \
docker run --rm --gpus all \
  -v "$DATASET_DIR":/input \
  -v "$INTERM_DIR":/output \
  -v "$BASE_DIR/../VocalRemover":/workspace \
  65839903f387 \
  python /workspace/test8.py \
  --input /input/tt/mix \
  --output1 /input/senkou/tt/VR_Kim/dialogue \
  --output2 /input/senkou/tt/VR_Kim/others \
  --model kim

echo "[Step 1] 完了しました。"

echo "[Step 2] 2段階目: モデルhq2を実行中..."


#docker run -it --rm --gpus all \
docker run --rm --gpus all \
  -v "$DATASET_DIR":/input \
  -v "$INTERM_DIR":/output \
  -v "$BASE_DIR/../VocalRemover":/workspace \
  65839903f387 \
  python /workspace/test8.py \
  --input /input/tt/mix \
  --output1 /input/senkou/tt/VR_HQ2/dialogue \
  --output2 /input/senkou/tt/VR_HQ2/others \
  --model hq


echo "[Step 2] 完了しました。"

<< COMMENTOUT
echo "[Step 3] 2段階目: htdemucsを実行中..."

#docker run -it --rm --gpus all \
docker run --rm --gpus all \
  -v "$DATASET_DIR":/input \
  -v "$INTERM_DIR":/output \
  -v "$BASE_DIR/../MVSEP-CDX23-Cinematic-Sound-Demixing":/workspace \
  4cc1f4657c1e \
  python /workspace/inferencetest.py \
  --input_audio /input/mix \
  --output_folder /output/tt973/MVSEP_HTDemucs \
  --high_quality

echo "[Step 3] 完了しました。"
#cv推論用でroformer,kim,htdemucsで実行
COMMENTOUT