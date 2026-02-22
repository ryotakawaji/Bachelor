import os
import glob
import numpy as np
import soundfile as sf
from tqdm import tqdm
import matplotlib.pyplot as plt
import random

# ==========================================
# 設定エリア
# ==========================================
GT_STEM_DIR = './0_data/test/music_gt'

# 3つのモデルの出力フォルダを指定
MODEL_A_DIR = './1_output/VR_Kim/music'  # Model A
MODEL_B_DIR = './1_output/VR_HQ2/music'  # Model B
MODEL_C_DIR = './1_output/Model_C/music' # Model C (新しく追加)

GRAPH_OUTPUT_NAME = "ensemble_3models_heatmap.png"
NUM_SAMPLES = 20
WEIGHT_STEP = 0.1 # 0.1刻みで探索

# ==========================================
# 関数定義
# ==========================================

def compute_sdr(reference, estimate, eps=1e-7):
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

def plot_heatmap(results, output_filename):
    """3モデルの結果をヒートマップで可視化"""
    # データを配列に変換
    w_a_list = []
    w_b_list = []
    scores = []

    for (wa, wb, wc), score in results.items():
        w_a_list.append(wa)
        w_b_list.append(wb)
        scores.append(score)

    # グラフ作成
    plt.figure(figsize=(10, 8))
    sc = plt.scatter(w_a_list, w_b_list, c=scores, cmap='viridis', s=200, marker='s')
    plt.colorbar(sc, label='Mean SDR (dB)')

    # ベストスコアを強調
    best_idx = np.argmax(scores)
    plt.scatter(w_a_list[best_idx], w_b_list[best_idx], color='red', s=300, marker='*', label='Best')

    plt.title('3-Model Ensemble Optimization', fontsize=14)
    plt.xlabel('Weight A', fontsize=12)
    plt.ylabel('Weight B', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # 補足テキスト
    plt.text(0.7, 0.8, "Note:\nWeight C is determined by\n1.0 - (Weight A + Weight B)", 
             transform=plt.gca().transAxes, bbox=dict(facecolor='white', alpha=0.8))

    plt.savefig(output_filename)
    plt.close()
    print(f"\n[Graph] ヒートマップを保存しました: {output_filename}")

# ==========================================
# メイン処理
# ==========================================

def main():
    random.seed(42)
    
    # ファイル検索
    search_path = os.path.join(MODEL_A_DIR, "*.wav")
    all_file_paths = glob.glob(search_path)
    all_filenames = [os.path.basename(f) for f in all_file_paths]

    if not all_filenames:
        print("エラー: ファイルが見つかりません。")
        return

    # サンプリング
    if len(all_filenames) > NUM_SAMPLES:
        selected_filenames = random.sample(all_filenames, NUM_SAMPLES)
    else:
        selected_filenames = all_filenames
    
    print(f"評価対象: {len(selected_filenames)} 件 (3モデル混合)")

    # ステップ生成 (0.0, 0.1, ... 1.0)
    # numpy.arangeを使うと浮動小数点の誤差が出るため整数で回して割る
    steps = [x / 10.0 for x in range(0, int(1.0/WEIGHT_STEP) + 1)]

    # 結果格納用: Key=(wa, wb, wc), Value=Mean_SDR
    ensemble_results = {}

    # --- データ読み込み (I/O負荷軽減のため先に全てメモリに乗せる) ---
    loaded_data = []
    for filename in tqdm(selected_filenames, desc="Loading Audio"):
        p_gt = os.path.join(GT_STEM_DIR, filename)
        p_a = os.path.join(MODEL_A_DIR, filename)
        p_b = os.path.join(MODEL_B_DIR, filename)
        p_c = os.path.join(MODEL_C_DIR, filename)

        if not (os.path.exists(p_gt) and os.path.exists(p_a) and os.path.exists(p_b) and os.path.exists(p_c)):
            continue
        
        try:
            wav_gt = load_audio(p_gt)
            wav_a = load_audio(p_a)
            wav_b = load_audio(p_b)
            wav_c = load_audio(p_c)
            
            # 長さ合わせ
            min_len = min(len(wav_gt), len(wav_a), len(wav_b), len(wav_c))
            loaded_data.append({
                'gt': wav_gt[:min_len],
                'a': wav_a[:min_len],
                'b': wav_b[:min_len],
                'c': wav_c[:min_len]
            })
        except:
            continue

    if not loaded_data:
        print("有効なデータがありません。")
        return

    # --- グリッドサーチ ---
    print("\n最適な重みを探索中...")
    
    best_score = -999.0
    best_weights = (0, 0, 0)

    # 二重ループ
    for wa in steps:
        # wb は 1.0 - wa を超えない範囲で回す
        # 浮動小数点の誤差を考慮して +0.001 の余裕を持たせる
        remaining = 1.0 - wa + 0.001
        
        for wb in steps:
            if wb > remaining:
                continue
            
            wc = 1.0 - (wa + wb)
            # 誤差で -0.000... になるのを防ぐ
            if wc < 0: wc = 0.0

            # 全曲の平均SDRを計算
            temp_scores = []
            for d in loaded_data:
                # アンサンブル計算 (3つ)
                mix = (d['a'] * wa) + (d['b'] * wb) + (d['c'] * wc)
                sdr = compute_sdr(d['gt'], mix)
                temp_scores.append(sdr)
            
            mean_sdr = np.mean(temp_scores)
            
            # キーとして保存
            ensemble_results[(wa, wb, wc)] = mean_sdr

            # ベスト更新
            if mean_sdr > best_score:
                best_score = mean_sdr
                best_weights = (wa, wb, wc)

    # --- 結果表示 ---
    print("\n" + "="*40)
    print("★ 探索完了 (3モデル)")
    print(f"Best Weights:")
    print(f"  Model A: {best_weights[0]:.1f}")
    print(f"  Model B: {best_weights[1]:.1f}")
    print(f"  Model C: {best_weights[2]:.1f}")
    print(f"Best Mean SDR: {best_score:.4f} dB")
    print("="*40)

    plot_heatmap(ensemble_results, GRAPH_OUTPUT_NAME)

if __name__ == "__main__":
    main()