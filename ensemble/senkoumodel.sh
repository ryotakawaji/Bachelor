set -e

# --- 設定：ディレクトリの定義 ---
BASE_DIR=$(pwd)


echo "=========================================="
echo "先行研究パイプラインを開始します"
echo "=========================================="
echo "1段階目を開始します"
echo "=========================================="
# ---------------------------------------------------------
# Step 1 speech/others分離
# ---------------------------------------------------------
echo "[Step 1] VocalRemoverkim実行中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR":/ensemble \
  -v "$BASE_DIR/../VocalRemover"/:/workspace \
  65839903f387 \
  python /workspace/final.py \
  --input /ensemble/0_data/IWtrailer.wav \
  --output /ensemble/3_final_ensemble/VR_Kim/IW \
  --model kim \

echo "[Step 1] VocalRemoverKim完了しました."

echo "=========================================="

echo "[Step 1] VocalRemoverHQ2実行中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR":/ensemble \
  -v "$BASE_DIR/../VocalRemover"/:/workspace \
  65839903f387 \
  python /workspace/final.py \
  --input /ensemble/0_data/IWtrailer.wav \
  --output /ensemble/3_final_ensemble/VR_HQ2/IW \
  --model hq \

echo "[Step 1] VocalRemoverHQ2完了しました."

echo "=========================================="
echo "[Step 1.5] 1段階目のdialogueをアンサンブル中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR"/:/ensemble \
  65839903f387 \
  python /ensemble/senkouensemble.py \
  --input1 /ensemble/3_final_ensemble/VR_Kim/IW/dialogue.wav \
  --input2 /ensemble/3_final_ensemble/VR_HQ2/IW/dialogue.wav \
  --input3 /ensemble/3_final_ensemble/MVSEP_HTDemucs/IW/dialogue.wav \
  --output /ensemble/3_final_ensemble/result/senkouIW \
  --weight1 10 \
  --weight2 4 \
  --weight3 2 \
  --name dialogue.wav \

echo "[Step 1.5] アンサンブル完了しました."
echo "=========================================="

echo "=========================================="
echo "[Step 1.5] 1段階目のdialogueをアンサンブル中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR"/:/ensemble \
  65839903f387 \
  python /ensemble/senkouensemble.py \
  --input1 /ensemble/3_final_ensemble/VR_Kim/IW/others.wav \
  --input2 /ensemble/3_final_ensemble/VR_HQ2/IW/others.wav \
  --input3 /ensemble/3_final_ensemble/MVSEP_HTDemucs/IW/others.wav \
  --output /ensemble/3_final_ensemble/result/senkouIW \
  --weight1 10 \
  --weight2 4 \
  --weight3 2 \
  --name others.wav \

echo "[Step 1.5] アンサンブル完了しました."
echo "=========================================="

# ---------------------------------------------------------
# Step 2: 2段階目の処理 (複数のモデルで推論)
# ---------------------------------------------------------



echo "=========================================="

echo "[Step 2] HTDemucsで実行中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR"/:/ensemble \
  -v "$BASE_DIR/../MVSEP-CDX23-Cinematic-Sound-Demixing":/workspace \
  4cc1f4657c1e \
  python /workspace/final2.py \
  --input_audio /ensemble/3_final_ensemble/result/senkouIW/others.wav \
  --output_folder /ensemble/3_final_ensemble/senkouIW \
  --high_quality
echo "[Step 2] HTDemucs完了しました."

