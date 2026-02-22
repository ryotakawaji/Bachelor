set -e

# --- 設定：ディレクトリの定義 ---
BASE_DIR=$(pwd)

echo "=========================================="
echo "testingパイプラインを開始します"
echo "=========================================="
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR":/ensemble \
  -v "$BASE_DIR/../MVSEP-CDX23-Cinematic-Sound-Demixing":/demucs \
  4cc1f4657c1e \
  audioresult = \
  python demucs/inference_final.py \
  --input_audio ensemble/0_data/IWtrailer.wav \
  --output_folder ensemble \
  --high_quality \

  #return でdialogueとothersを返す