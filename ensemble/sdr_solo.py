import os
import glob
import numpy as np
import soundfile as sf
from tqdm import tqdm
#import matplotlib.pyplot as plt  # グラフ描画用ライブラリ
import random

# ==========================================
# 設定エリア
# ==========================================
GT_STEM_DIR = 'database/speech'
MODEL_A_STEM_DIR = 'workspace/1_output/VR_Kim/dialogue'

# グラフの保存名
GRAPH_OUTPUT_NAME = "sdr_weight_result.png"

# 抽出するサンプル数
NUM_SAMPLES = 50

# 探索する重みのステップ
#WEIGHT_STEPS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# ==========================================
# 関数定義
# ==========================================

def compute_sdr(reference, estimate, eps=1e-7):
    """SDR計算 (Scale-Dependent)"""
    length = min(len(reference), len(estimate))
    ref = reference[:length]
    est = estimate[:length]

    # Scaling
    dot_prod = np.sum(ref * est)
    est_energy = np.sum(est ** 2)
    scale = dot_prod / (est_energy + eps)
    est_scaled = scale * est

    # SDR
    numerator = np.sum(ref ** 2)
    denominator = np.sum((ref - est_scaled) ** 2)
    sdr = 10 * np.log10(numerator / (denominator + eps))
    return sdr

def load_audio(path):
    data, sr = sf.read(path)
    if len(data.shape) > 1:
        data = data.mean(axis=1)
    return data

#def plot_results(weights, scores, output_filename):
    """結果をグラフにして保存する関数"""
    plt.figure(figsize=(10, 6))
    
    # 折れ線グラフを描画
    plt.plot(weights, scores, marker='o', linestyle='-', color='blue', label='Mean SDR')
    
    # 最大値（ベストスコア）を赤色で強調
    best_idx = np.argmax(scores)
    best_weight = weights[best_idx]
    best_score = scores[best_idx]
    
    plt.plot(best_weight, best_score, marker='*', color='red', markersize=15, 
             label=f'Best: {best_score:.2f}dB (w={best_weight})')

    # ラベルとタイトル
    plt.title('Ensemble Weight Optimization (SDR)', fontsize=14)
    plt.xlabel('Weight of Model A (VR_Kim)', fontsize=12)
    plt.ylabel('Mean SDR (dB)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    # X軸のメモリを0.1刻みに設定
    plt.xticks(weights)

    # 保存
    plt.savefig(output_filename)
    plt.close() # メモリ解放
    print(f"\n[Graph] グラフを保存しました: {output_filename}")

# ==========================================
# メイン処理
# ==========================================

def main():
    results_by_weight = []
    
    # 再現性のためシードを固定（毎回同じ20個が選ばれます）
    random.seed(42)

    search_path = os.path.join(MODEL_A_STEM_DIR, "*.wav")
    #print( search_path)
    file_paths = glob.glob(search_path)
    #print( file_paths)
    filenames = [os.path.basename(f) for f in file_paths]
    
    print(f"評価対象件数: {len(filenames)} 件")
    if len(filenames) == 0:
        print("エラー: ファイルが見つかりません。")
        return
    
    # --- 20個ランダム抽出 ---
    if len(filenames) > NUM_SAMPLES:
        selected_filenames = random.sample(filenames, NUM_SAMPLES)
        print(f"-> ここからランダムに {NUM_SAMPLES} 件を抽出して評価します。")
    else:
        selected_filenames = filenames
        print(f"-> ファイル数が {NUM_SAMPLES} 未満のため、全件({len(filenames)}件)評価します。")

    #results_by_weight = {w: [] for w in WEIGHT_STEPS}

    # --- 計算ループ ---
    for filename in tqdm(selected_filenames, desc="Processing"):
        path_gt = os.path.join(GT_STEM_DIR, filename)
        path_a = os.path.join(MODEL_A_STEM_DIR, filename)
        #path_b = os.path.join(MODEL_B_STEM_DIR, filename)

        if not (os.path.exists(path_gt) and os.path.exists(path_a)): #and os.path.exists(path_b)):
            continue

        try:
            wav_gt = load_audio(path_gt)
            wav_a = load_audio(path_a)
            #wav_b = load_audio(path_b)
        except:
            continue

        min_len = min(len(wav_gt), len(wav_a)) #, len(wav_b))
        wav_gt = wav_gt[:min_len]
        wav_a = wav_a[:min_len]
        #wav_b = wav_b[:min_len]

        sdr = compute_sdr(wav_gt, wav_a)
        results_by_weight.append(sdr)

    score = np.mean(results_by_weight)
    print(f"★ Best SDR: {score:.4f} dB")
    print("-" * 40)
  
"""
        for w in WEIGHT_STEPS:
            ensemble_wav = (wav_a * w) + (wav_b * (1.0 - w))
            sdr = compute_sdr(wav_gt, ensemble_wav)
            results_by_weight[w].append(sdr)
"""
        
"""
    # --- 集計 ---
    if not any(results_by_weight.values()):
        print("有効な結果がありませんでした。")
        return
"""

"""   
    # 平均スコアのリストを作成
    avg_scores = []
    valid_weights = []

    print("\n=== 重み探索結果 ===")
    best_score = -999.0
    best_weight = 0.0

    for w in WEIGHT_STEPS:
        if not results_by_weight[w]:
            continue
        
        score = np.mean(results_by_weight[w])
        avg_scores.append(score)
        valid_weights.append(w)
        
        print(f"Weight A: {w:.1f} | SDR: {score:.4f} dB")
        
        if score > best_score:
            best_score = score
            best_weight = w

    print("-" * 40)
    print(f"★ Best Weight A: {best_weight}")
    print(f"★ Best SDR: {best_score:.4f} dB")
    print("-" * 40)

    # --- グラフ作成関数の呼び出し ---
    #plot_results(valid_weights, avg_scores, GRAPH_OUTPUT_NAME)
    """



if __name__ == "__main__":
    main()

"""
docker run --rm 
-v /mnt/sda1/dnr_v2/tt/:/database 
-v /home/ryotakawji/createmodels/ensemble/:/workspace 
3ae1b9872afd 
python workspace/sdr_solo.py
"""