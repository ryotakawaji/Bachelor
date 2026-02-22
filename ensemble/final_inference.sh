set -e

# --- 設定：ディレクトリの定義 ---
BASE_DIR=$(pwd)


echo "=========================================="
echo "音源分離パイプラインを開始します"
echo "=========================================="
echo "1段階目を開始します"
echo "=========================================="
# ---------------------------------------------------------
# Step 1 speech/others分離
# ---------------------------------------------------------
echo "[Step 1] VocalRemover実行中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR":/ensemble \
  -v "$BASE_DIR/../VocalRemover"/:/workspace \
  65839903f387 \
  python /workspace/final.py \
  --input /ensemble/0_data/IWtrailer.wav \
  --output /ensemble/3_final_ensemble/VR_Roformer/IW \
  --model roformer \

echo "[Step 1] VocalRemover完了しました."

echo "=========================================="

echo "[Step 1] HTDemucsで実行中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR"/:/ensemble \
  -v "$BASE_DIR/../MVSEP-CDX23-Cinematic-Sound-Demixing":/workspace \
  4cc1f4657c1e \
  python /workspace/final1.py \
  --input_audio /ensemble/0_data/IWtrailer.wav \
  --output_folder /ensemble/3_final_ensemble/MVSEP_HTDemucs/IW \
  --high_quality
echo "[Step 1] HTDemucs完了しました."

echo "=========================================="
echo "[Step 1.5] 1段階目のdialogueをアンサンブル中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR"/:/ensemble \
  65839903f387 \
  python /ensemble/final_ensemble.py \
  --input1 /ensemble/3_final_ensemble/VR_Roformer/IW/dialogue.wav \
  --input2 /ensemble/3_final_ensemble/MVSEP_HTDemucs/IW/dialogue.wav \
  --output /ensemble/3_final_ensemble/result/ \
  --weight1 0.15 \
  --weight2 0.85 \
  --name dialogue.wav \

echo "[Step 1.5] アンサンブル完了しました."
echo "=========================================="

echo "=========================================="
echo "[Step 1.5] 1段階目のothersをアンサンブル中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR"/:/ensemble \
  65839903f387 \
  python /ensemble/final_ensemble.py \
  --input1 /ensemble/3_final_ensemble/VR_Roformer/IW/others.wav \
  --input2 /ensemble/3_final_ensemble/MVSEP_HTDemucs/IW/others.wav \
  --output /ensemble/3_final_ensemble/result/IW \
  --weight1 0.15 \
  --weight2 0.85 \
  --name others.wav \

echo "[Step 1.5] アンサンブル完了しました."
echo "=========================================="

# ---------------------------------------------------------
# Step 2: 2段階目の処理 (複数のモデルで推論)
# ---------------------------------------------------------
echo "[Step 2] Bandit実行中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR"/:/ensemble \
  -v "$BASE_DIR/../Bandit/bandit"/:/workspace \
  da5743c51010 \
  python /workspace/final.py \
  --file_path ensemble/3_final_ensemble/result/IW/others.wav \
  --output_dir ensemble/3_final_ensemble/Bandit/IW \


echo "[Step 2] Bandit完了しました."


echo "=========================================="

echo "[Step 2] HTDemucsで実行中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR"/:/ensemble \
  -v "$BASE_DIR/../MVSEP-CDX23-Cinematic-Sound-Demixing":/workspace \
  4cc1f4657c1e \
  python /workspace/final2.py \
  --input_audio /ensemble/3_final_ensemble/result/IW/others.wav \
  --output_folder /ensemble/3_final_ensemble/MVSEP_HTDemucs/IW \
  --high_quality
echo "[Step 2] HTDemucs完了しました."

echo "=========================================="
echo "[Step 2.5] 2段階目のmusicをアンサンブル中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR"/:/ensemble \
  65839903f387 \
  python /ensemble/final_ensemble.py \
  --input1 /ensemble/3_final_ensemble/Bandit/IW/music.wav \
  --input2 /ensemble/3_final_ensemble/MVSEP_HTDemucs/IW/music.wav \
  --output /ensemble/3_final_ensemble/result/IW \
  --weight1 0.76 \
  --weight2 0.24 \
  --name music.wav \

echo "[Step 2.5] アンサンブル完了しました."
echo "=========================================="

echo "[Step 2.5] 2段階目のsfxをアンサンブル中..."
docker run --rm --gpus all \
  -e PYTHONUNBUFFERED=1 \
  -v "$BASE_DIR"/:/ensemble \
  65839903f387 \
  python /ensemble/final_ensemble.py \
  --input1 /ensemble/3_final_ensemble/Bandit/IW/effects.wav \
  --input2 /ensemble/3_final_ensemble/MVSEP_HTDemucs/IW/effect.wav \
  --output /ensemble/3_final_ensemble/result/IW \
  --weight1 0.80 \
  --weight2 0.20 \
  --name sfx.wav \

echo "[Step 2.5] アンサンブル完了しました."
echo "=========================================="
