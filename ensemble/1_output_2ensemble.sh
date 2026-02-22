set -e

# --- 設定：ディレクトリの定義 ---
BASE_DIR=$(pwd)
#DATASET_DIR="/mnt/sda1/dnr_v2"
#INTERM_DIR="$BASE_DIR/1_output" # 1段階目の出力ディレクトリ
#OUTPUT_DIR="$BASE_DIR/2_output" # 2段階目の出力ディレクトリ
#FINAL_DIR="$BASE_DIR/3_final_ensemble" # 最終出力ディレクトリ

echo "1音声アンサンブル実行中"
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR"/:/workspace \
  -v "$BASE_DIR"/../MVSEP-CDX23-Cinematic-Sound-Demixing/:/htdemucs \
  -v "$BASE_DIR"/../VocalRemover/:/vr \ 
  4cc1f4657c1e \
  python /workspace/1_output2_ensemble.py \
  --inputa /workspace/3_final_ensemble/MVSEP_HTDemucs/IW \
  --inputb /workspace/1_output/tt973/MVSEP_HTDemucs/dialogue \
  --output /workspace/2_output/tt973/dialogue \
  --weight1 0.15 \
  --weight2 0.85 \
  --name dialogue.wav
  
echo "dialogue 計測テスト終了"