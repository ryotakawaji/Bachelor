set -e

# --- 設定：ディレクトリの定義 ---
BASE_DIR=$(pwd)
DATASET_DIR="/mnt/sda1/dnr_v2/cv"
INTERM_DIR="$BASE_DIR/1_output" # 1段階目の出力ディレクトリ

echo "=========================================="
echo "ttデータ処理の1段階目を開始します"
echo "=========================================="
<< COMMENTOUT
echo "[Step 1_1] VR_Kimモデルを実行中..."
docker run --rm --gpus all \
  -v "$DATASET_DIR":/input \
  -v "$INTERM_DIR":/output \
  -v "$BASE_DIR/../VocalRemover":/workspace \
  3ae1b9872afd \
  python workspace/test7_folder.py \
  --input /input \
  --output1 /output/VR_Kim/dialogue \
  --output2 /output/VR_Kim/others \
  --model kim 

echo "[Step 1_1] VR_HQ2モデルを実行中..."
docker run --rm --gpus all \
  -v "$DATASET_DIR":/input \
  -v "$INTERM_DIR":/output \
  -v "$BASE_DIR/../VocalRemover":/workspace \
  3ae1b9872afd \
  python workspace/test7_folder.py \
  --input /input \
  --output1 /output/VR_HQ2/dialogue \
  --output2 /output/VR_HQ2/others \
  --model hq 
COMMENTOUT
echo "[Step 2] 2段階目: モデルHTDemucsを実行中..."

docker run -it --rm --gpus all \
  -v "$DATASET_DIR":/input \
  -v "$INTERM_DIR":/output \
  -v "$BASE_DIR/../MVSEP-CDX23-Cinematic-Sound-Demixing":/workspace \
  4cc1f4657c1e \
  python /workspace/inferencetest.py \
  --input_audio /input/mix \
  --output_folder /output/MVSEP_HTDemucs \
  --high_quality

echo "[Step 1] 完了しました。"