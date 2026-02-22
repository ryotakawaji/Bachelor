import os
import glob
import numpy as np
import soundfile as sf
from tqdm import tqdm

# ★修正1: Docker/サーバー環境用の設定 (必ず pyplot の前に書く)
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt

# ==========================================
# 設定エリア
# ==========================================
NUM_SAMPLES = 100
GT_DIR      = './database/cv/speech'
MODEL_A_DIR = './workspace/1_output/cv100/VR_Kim/dialogue'
MODEL_B_DIR = './workspace/1_output/cv100/VR_Roformer/dialogue'
MODEL_C_DIR = './workspace/1_output/cv100/MVSEP_HTDemucs/dialogue'

WEIGHT_STEP = 0.1

# ★修正2: ホストから見えるディレクトリに保存するようにパスを変更
# (もしディレクトリがない場合は自動作成するように後で処理を入れています)
OUTPUT_DIR = './workspace/1_output/cv100' 
GRAPH_NAME = os.path.join(OUTPUT_DIR, "ensemble_optimization_result.png")

# 読み込む最大秒数
MAX_DURATION_SEC = 60 

# ==========================================
# 関数定義
# ==========================================
def compute_sdr(reference, estimate, eps=1e-7):
    length = min(len(reference), len(estimate))
    ref = reference[:length]
    est = estimate[:length]
    
    dot_prod = np.sum(ref * est)
    est_energy = np.sum(est ** 2)
    scale = dot_prod / (est_energy + eps)
    est_scaled = scale * est

    numerator = np.sum(ref ** 2)
    denominator = np.sum((ref - est_scaled) ** 2)
    sdr = 10 * np.log10(numerator / (denominator + eps))
    return sdr

def load_audio(path, max_sec=MAX_DURATION_SEC):
    try:
        info = sf.info(path)
        sr = info.samplerate
        frames_to_read = int(sr * max_sec)
        data, _ = sf.read(path, stop=frames_to_read)
        if len(data.shape) > 1:
            data = data.mean(axis=1)
        return data
    except Exception as e:
        print(f"Error loading {os.path.basename(path)}: {e}")
        return np.zeros(100)

def plot_heatmap(results, output_filename):
    w_a_list, w_b_list, scores = [], [], []
    for (wa, wb, wc), score in results.items():
        w_a_list.append(wa)
        w_b_list.append(wb)
        scores.append(score)

    plt.figure(figsize=(10, 8))
    sc = plt.scatter(w_a_list, w_b_list, c=scores, cmap='viridis', s=200, marker='s')
    cbar = plt.colorbar(sc)
    cbar.set_label('Mean SDR (dB)', rotation=270, labelpad=15)
    best_idx = np.argmax(scores)
    plt.scatter(w_a_list[best_idx], w_b_list[best_idx], color='red', s=300, marker='*', label='Best')
    plt.title(f'Ensemble Weight Optimization (Top {NUM_SAMPLES} samples)', fontsize=14)
    plt.xlabel('Weight Model A', fontsize=12)
    plt.ylabel('Weight Model B', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # 保存処理
    plt.savefig(output_filename)
    plt.close()
    print(f"\n[Graph] グラフを保存しました: {output_filename}")

# ==========================================
# メイン処理
# ==========================================
def main():
    # 保存先ディレクトリの確認と作成
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    search_path = os.path.join(MODEL_A_DIR, "*.wav")
    
    try:
        all_files = sorted(glob.glob(search_path), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    except ValueError:
        print("警告: ファイル名に数字以外が含まれているため、通常のソートを行います。")
        all_files = sorted(glob.glob(search_path))

    target_files = all_files[:NUM_SAMPLES]
    filenames = [os.path.basename(f) for f in target_files]

    print(f"データ読み込み中: {len(filenames)} 件 (各ファイル先頭 {MAX_DURATION_SEC}秒)...")

    loaded_data = []
    for filename in tqdm(filenames, desc="Loading Audio"):
        p_gt = os.path.join(GT_DIR, filename)
        p_a  = os.path.join(MODEL_A_DIR, filename)
        p_b  = os.path.join(MODEL_B_DIR, filename)
        p_c  = os.path.join(MODEL_C_DIR, filename)

        if not (os.path.exists(p_gt) and os.path.exists(p_a) and 
                os.path.exists(p_b) and os.path.exists(p_c)):
            continue

        try:
            d_gt = load_audio(p_gt)
            d_a  = load_audio(p_a)
            d_b  = load_audio(p_b)
            d_c  = load_audio(p_c)
            min_len = min(len(d_gt), len(d_a), len(d_b), len(d_c))
            if min_len < 100: continue

            loaded_data.append({
                'gt': d_gt[:min_len], 'a': d_a[:min_len], 'b': d_b[:min_len], 'c': d_c[:min_len]
            })
        except:
            continue

    if not loaded_data:
        print("有効なデータがありませんでした。")
        return

    print("\n最適なウエイトを探索中...")
    steps = [round(x * WEIGHT_STEP, 2) for x in range(int(1.0/WEIGHT_STEP) + 1)]
    best_score = -999.0
    best_weights = (0, 0, 0)
    results = {}

    for wa in tqdm(steps, desc="Grid Search"):
        remaining = 1.0 - wa
        valid_b_steps = [wb for wb in steps if wb <= remaining + 0.001]
        
        for wb in valid_b_steps:
            wc = 1.0 - (wa + wb)
            if wc < 0: wc = 0.0
            
            temp_scores = []
            for d in loaded_data:
                mix = (d['a'] * wa) + (d['b'] * wb) + (d['c'] * wc)
                temp_scores.append(compute_sdr(d['gt'], mix))
            
            mean_sdr = np.mean(temp_scores)
            results[(wa, wb, wc)] = mean_sdr
            
            if mean_sdr > best_score:
                best_score = mean_sdr
                best_weights = (wa, wb, wc)

    print("\n" + "="*40)
    print("★ 最適ウエイト発見")
    print("-" * 40)
    print(f"Model A Weight: {best_weights[0]:.2f}")
    print(f"Model B Weight: {best_weights[1]:.2f}")
    print(f"Model C Weight: {best_weights[2]:.2f}")
    print("-" * 40)
    print(f"Best Mean SDR : {best_score:.4f} dB")
    print("="*40)
    
    # グラフ保存実行
    plot_heatmap(results, GRAPH_NAME)

if __name__ == "__main__":
    main()