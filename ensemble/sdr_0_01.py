import os
import glob
import numpy as np
import soundfile as sf
from tqdm import tqdm

# ★修正1: Docker環境用の設定
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==========================================
# 設定エリア
# ==========================================
GT_STEM_DIR = 'database/music'  # 正解データのディレクトリ
MODEL_A_STEM_DIR = 'workspace/2_output/cv100/Bandit/music'
MODEL_B_STEM_DIR = 'workspace/2_output/cv100/MVSEP_HTDemucs/music'

# グラフ保存先
GRAPH_OUTPUT_NAME = "workspace/sdr_weight_cv100_2sfx_music.png"

# ★修正2: 評価に使用するファイル数（数値順の上からN個）
NUM_SAMPLES = 100
# メモリ不足防止のための読み込み秒数制限（先頭60秒のみ使用）
MAX_DURATION_SEC = 60

# ★修正3: 重み探索の範囲設定
CENTER_WEIGHT = 0.8   # ← 前回の実験でベストだった値をここに入力
SEARCH_RADIUS = 0.15  # 前後どれくらい探すか (例: 0.6 ± 0.15 -> 0.45 ~ 0.75)
STEP_SIZE     = 0.01  # 刻み幅 (1%)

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

def load_audio(path, max_sec=MAX_DURATION_SEC):
    """指定秒数だけ読み込む"""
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
        return np.zeros(100) # エラー時はダミー

def plot_results(weights, scores, output_filename):
    """結果をグラフにして保存する関数"""
    plt.figure(figsize=(10, 6))
    
    # 折れ線グラフを描画
    plt.plot(weights, scores, marker='o', linestyle='-', markersize=4, color='blue', label='Mean SDR')
    
    # 最大値（ベストスコア）を赤色で強調
    best_idx = np.argmax(scores)
    best_weight = weights[best_idx]
    best_score = scores[best_idx]
    
    plt.plot(best_weight, best_score, marker='*', color='red', markersize=15, 
             label=f'Best: {best_score:.4f}dB (w={best_weight:.2f})')

    plt.title(f'Fine-tuning Weight (Center={CENTER_WEIGHT}, Step={STEP_SIZE})', fontsize=14)
    plt.xlabel('Weight of Model A', fontsize=12)
    plt.ylabel('Mean SDR (dB)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    # 保存
    plt.savefig(output_filename)
    plt.close()
    print(f"\n[Graph] グラフを保存しました: {output_filename}")

# ==========================================
# メイン処理
# ==========================================

def main():
    # ディレクトリ確認
    if not os.path.exists(os.path.dirname(GRAPH_OUTPUT_NAME)):
        os.makedirs(os.path.dirname(GRAPH_OUTPUT_NAME), exist_ok=True)

    # --- 重みリストの生成 ---
    # CENTER_WEIGHTを中心に、範囲を作成
    min_w = max(0.0, CENTER_WEIGHT - SEARCH_RADIUS)
    max_w = min(1.0, CENTER_WEIGHT + SEARCH_RADIUS)
    
    # np.arangeで生成し、浮動小数点の誤差を丸める
    weight_steps = np.arange(min_w, max_w + 0.0001, STEP_SIZE)
    weight_steps = [round(w, 2) for w in weight_steps]

    print(f"探索範囲: {weight_steps[0]} ～ {weight_steps[-1]} (計{len(weight_steps)}ステップ)")

    # --- ファイルリスト取得とソート ---
    search_path = os.path.join(MODEL_B_STEM_DIR, "*.wav")
    
    # 数値順ソート (1.wav, 2.wav...)
    try:
        all_files = sorted(glob.glob(search_path), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    except ValueError:
        print("警告: ファイル名に数字以外が含まれているため通常のソートを使用します")
        all_files = sorted(glob.glob(search_path))
    
    # 先頭N個に絞る
    target_files = all_files[:NUM_SAMPLES]
    filenames = [os.path.basename(f) for f in target_files]

    print(f"評価対象件数: {len(filenames)} 件 (Top {NUM_SAMPLES})")
    if len(filenames) == 0:
        print("エラー: ファイルが見つかりません。")
        return

    # 結果格納用
    results_by_weight = {w: [] for w in weight_steps}

    # --- 計算ループ ---
    for filename in tqdm(filenames, desc="Processing"):
        path_gt = os.path.join(GT_STEM_DIR, filename)
        path_a = os.path.join(MODEL_A_STEM_DIR, filename)
        path_b = os.path.join(MODEL_B_STEM_DIR, filename)

        if not (os.path.exists(path_gt) and os.path.exists(path_a) and os.path.exists(path_b)):
            continue

        try:
            wav_gt = load_audio(path_gt)
            wav_a = load_audio(path_a)
            wav_b = load_audio(path_b)
        except:
            continue

        min_len = min(len(wav_gt), len(wav_a), len(wav_b))
        if min_len < 100: continue # 短すぎるデータはスキップ

        wav_gt = wav_gt[:min_len]
        wav_a = wav_a[:min_len]
        wav_b = wav_b[:min_len]

        # 指定された細かい範囲で計算
        for w in weight_steps:
            ensemble_wav = (wav_a * w) + (wav_b * (1.0 - w))
            sdr = compute_sdr(wav_gt, ensemble_wav)
            results_by_weight[w].append(sdr)

    # --- 集計 ---
    if not any(results_by_weight.values()):
        print("有効な結果がありませんでした。")
        return

    avg_scores = []
    valid_weights = []

    print("\n=== 重み探索結果 (Top 5) ===")
    
    # 一旦リスト化してソート用データを作る
    final_results = []
    for w in weight_steps:
        if not results_by_weight[w]: continue
        score = np.mean(results_by_weight[w])
        final_results.append((w, score))
        avg_scores.append(score)
        valid_weights.append(w)

    # スコアが良い順にソートして上位を表示
    final_results.sort(key=lambda x: x[1], reverse=True)
    
    best_weight = final_results[0][0]
    best_score = final_results[0][1]

    for i, (w, score) in enumerate(final_results[:5]):
        print(f"Rank {i+1}: Weight A = {w:.2f} | SDR = {score:.4f} dB")

    print("-" * 40)
    print(f"★ Best Weight A: {best_weight:.2f}")
    print(f"★ Best SDR: {best_score:.4f} dB")
    print("-" * 40)

    plot_results(valid_weights, avg_scores, GRAPH_OUTPUT_NAME)

if __name__ == "__main__":
    main()