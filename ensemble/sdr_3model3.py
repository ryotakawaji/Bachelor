import os
import glob
import numpy as np
import soundfile as sf
from tqdm import tqdm

import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt

# ==========================================
# 設定エリア
# ==========================================
NUM_SAMPLES = 50
GT_DIR      = './database/cv/speech'
MODEL_A_DIR = './workspace/1_output/cv100/VR_Kim/dialogue'
MODEL_B_DIR = './workspace/1_output/cv100/VR_Roformer/dialogue'
MODEL_C_DIR = './workspace/1_output/cv100/MVSEP_HTDemucs/dialogue'

# ★重要: 前回の0.1刻みの結果を入力してください
CENTER_A = 0.15  # 例: Model A のベストが 0.6 だった場合
CENTER_B = 0.15  # 例: Model B のベストが 0.3 だった場合

# 探索範囲 (中心から ±0.15 の範囲を探す)
SEARCH_RADIUS = 0.15 
# 探索ステップ (1%刻み)
WEIGHT_STEP = 0.01

OUTPUT_DIR = './workspace/1_output' 
GRAPH_NAME = os.path.join(OUTPUT_DIR, "ensemble_optimization_zoom.png")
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
    except:
        return np.zeros(100)

def plot_heatmap(results, output_filename):
    w_a_list, w_b_list, scores = [], [], []
    for (wa, wb, wc), score in results.items():
        w_a_list.append(wa)
        w_b_list.append(wb)
        scores.append(score)

    plt.figure(figsize=(10, 8))
    # 範囲が狭いので点は大きめにする
    sc = plt.scatter(w_a_list, w_b_list, c=scores, cmap='viridis', s=150, marker='s', edgecolors='none')
    cbar = plt.colorbar(sc)
    cbar.set_label('Mean SDR (dB)', rotation=270, labelpad=15)
    best_idx = np.argmax(scores)
    plt.scatter(w_a_list[best_idx], w_b_list[best_idx], color='red', s=300, marker='*', label='Best')
    
    plt.title(f'Zoomed Search (Center A={CENTER_A}, B={CENTER_B})', fontsize=14)
    plt.xlabel('Weight Model A', fontsize=12)
    plt.ylabel('Weight Model B', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_filename)
    plt.close()
    print(f"\n[Graph] 保存完了: {output_filename}")

# ==========================================
# メイン処理
# ==========================================
def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- ファイル準備 (省略なし) ---
    search_path = os.path.join(MODEL_A_DIR, "*.wav")
    try:
        all_files = sorted(glob.glob(search_path), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    except:
        all_files = sorted(glob.glob(search_path))
    filenames = [os.path.basename(f) for f in all_files[:NUM_SAMPLES]]

    print(f"データ読み込み中: {len(filenames)} 件...")
    loaded_data = []
    for filename in tqdm(filenames, desc="Loading"):
        p_gt = os.path.join(GT_DIR, filename)
        p_a, p_b, p_c = [os.path.join(d, filename) for d in [MODEL_A_DIR, MODEL_B_DIR, MODEL_C_DIR]]
        
        if not all(os.path.exists(p) for p in [p_gt, p_a, p_b, p_c]): continue
        
        try:
            d_gt = load_audio(p_gt)
            d_a, d_b, d_c = load_audio(p_a), load_audio(p_b), load_audio(p_c)
            min_len = min(len(d_gt), len(d_a), len(d_b), len(d_c))
            if min_len < 100: continue
            loaded_data.append({'gt': d_gt[:min_len], 'a': d_a[:min_len], 'b': d_b[:min_len], 'c': d_c[:min_len]})
        except: continue

    if not loaded_data: return

    # --- 範囲限定ステップの生成 ---
    # 中心点 ± RADIUS の範囲を作成（ただし0.0～1.0に収める）
    min_a = max(0.0, CENTER_A - SEARCH_RADIUS)
    max_a = min(1.0, CENTER_A + SEARCH_RADIUS)
    
    min_b = max(0.0, CENTER_B - SEARCH_RADIUS)
    max_b = min(1.0, CENTER_B + SEARCH_RADIUS)

    # arangeで範囲作成
    steps_a = np.arange(min_a, max_a + 0.0001, WEIGHT_STEP)
    steps_b = np.arange(min_b, max_b + 0.0001, WEIGHT_STEP)
    
    # 丸め誤差対策
    steps_a = [round(x, 2) for x in steps_a]
    steps_b = [round(x, 2) for x in steps_b]

    print(f"\n範囲限定探索を開始 (A: {steps_a[0]}~{steps_a[-1]}, B: {steps_b[0]}~{steps_b[-1]})")
    
    best_score = -999.0
    best_weights = (0, 0, 0)
    results = {}

    for wa in tqdm(steps_a, desc="Zoom Search"):
        # 合計が1.0を超えないかチェックしながら回す
        remaining = 1.0 - wa
        
        for wb in steps_b:
            # 制約: Bは残りの範囲内で、かつ Bの探索範囲内であること
            if wb > remaining + 0.001: continue
            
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
    print("★ 最適ウエイト発見 (Zoom)")
    print("-" * 40)
    print(f"Model A Weight: {best_weights[0]:.2f}")
    print(f"Model B Weight: {best_weights[1]:.2f}")
    print(f"Model C Weight: {best_weights[2]:.2f}")
    print("-" * 40)
    print(f"Best Mean SDR : {best_score:.4f} dB")
    print("="*40)
    
    plot_heatmap(results, GRAPH_NAME)

if __name__ == "__main__":
    main()