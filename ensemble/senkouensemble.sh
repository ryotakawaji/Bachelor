set -e

# --- 設定：ディレクトリの定義 ---
BASE_DIR=$(pwd)
DATASET_DIR="/mnt/sda1/dnr_v2"
INTERM_DIR="$BASE_DIR/1_output" # 1段階目の出力ディレクトリ
echo "start senkou ensemble"
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR":/workspace \
  -v "$DATASET_DIR/senkou/tt":/database \
  65839903f387 \
  python /workspace/senkouensemble.py \
  -i1 /database/VR_Kim/others \
  -i2 /database/VR_HQ2/others \
  -i3 /workspace/1_output/tt973/MVSEP_HTDemucs/others \
  -o /database/ensemble/others \
  -w1 10 \
  -w2 4 \
  -w3 2 \