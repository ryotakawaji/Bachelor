import os
import glob
import numpy as np
import soundfile as sf
from tqdm import tqdm

# ==========================================
# 設定エリア
# ==========================================
# 評価に使用するファイル数（上から順に）
NUM_SAMPLES = 973

# 各フォルダのパス (環境に合わせて書き換えてください)
DATA_DIR      = './database/tt/sfx'       # 正解データ
MODEL_A_DIR = './workspace/'      # Model A
#MODEL_B_DIR = './workspace/2_output/cv100/MVSEP_HTDemucs/dialogue'      # Model B
#MODEL_C_DIR = './workspace/1_output/cv100/MVSEP_HTDemucs/dialogue'     # Model C

# ==========================================
# 関数定義
# ==========================================
def compute_sdr(reference, estimate, eps=1e-7):
    """SDX2023仕様: 最小二乗法でスケーリング後にSDR計算"""
    # 長さ合わせ
    length = min(len(reference), len(estimate))
    ref = reference[:length]
    est = estimate[:length]

    # Scaling (推論の音量を正解に合わせる)
    dot_prod = np.sum(ref * est)
    est_energy = np.sum(est ** 2)
    scale = dot_prod / (est_energy + eps)
    est_scaled = scale * est

    # SDR計算
    numerator = np.sum(ref ** 2)
    denominator = np.sum((ref - est_scaled) ** 2)
    sdr = 10 * np.log10(numerator / (denominator + eps))
    return sdr

def load_audio(path):
    data, sr = sf.read(path)
    # ステレオならモノラル化（簡易実装）
    if len(data.shape) > 1:
        data = data.mean(axis=1)
    return data

# ==========================================
# メイン処理
# ==========================================
def main():
    # Model Aのフォルダを基準にファイルリストを作成
    search_path = os.path.join(MODEL_A_DIR, "*.wav")
    all_files = sorted(glob.glob(search_path), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))    #print(f"all_files: {all_files}")
    
    # 上から50個を取得
    target_files = all_files[:NUM_SAMPLES]
    #print(f"target_files: {target_files}")
    filenames = [os.path.basename(f) for f in target_files]

    print(f"評価対象: {len(filenames)} 件 (Top {NUM_SAMPLES})")

    scores_a = []
    #scores_b = []
    #scores_c = []

    for filename in tqdm(filenames, desc="Evaluating Single Models"):
        # パス生成
        p_gt = os.path.join(DATA_DIR, filename)
        p_a  = os.path.join(MODEL_A_DIR, filename)
        #p_b  = os.path.join(MODEL_B_DIR, filename)
        #p_c  = os.path.join(MODEL_C_DIR, filename)

        # 全て揃っているか確認
        if not (os.path.exists(p_gt) and os.path.exists(p_a)):
            #    and os.path.exists(p_b) and os.path.exists(p_c)):
            print(f"Skipping {filename}: File missing")
            continue

        try:
            wav_gt = load_audio(p_gt)
            wav_a  = load_audio(p_a)
            #wav_b  = load_audio(p_b)
            #wav_c  = load_audio(p_c)
        except Exception as e:
            print(f"Error reading {filename}: {e}")
            continue

        # 計算
        scores_a.append(compute_sdr(wav_gt, wav_a))
        #scores_b.append(compute_sdr(wav_gt, wav_b))
        #scores_c.append(compute_sdr(wav_gt, wav_c))

    # 結果表示
    print("\n" + "="*40)
    print(f"単一モデル評価結果 (n={len(scores_a)})")
    print("-" * 40)
    print(f"Model A Mean SDR: {np.mean(scores_a):.4f} dB")
    #print(f"Model B Mean SDR: {np.mean(scores_b):.4f} dB")
    #print(f"Model C Mean SDR: {np.mean(scores_c):.4f} dB")
    print("="*40)

if __name__ == "__main__":
    main()