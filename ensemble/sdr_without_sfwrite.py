import os
import glob
import numpy as np
import soundfile as sf
from tqdm import tqdm
import argparse


# ==========================================
# 関数定義
# ==========================================

def compute_sdr(reference, estimate, eps=1e-7):
    """SDR計算 (Scale-Dependent: 音量合わせを含む)"""
    length = min(len(reference), len(estimate))
    ref = reference[:length]
    est = estimate[:length]

    # Scaling (推論結果の音量を正解に合わせる処理)
    # これがあるため、ウエイトの合計が1.0でなくてもSDRは正しく計算されます
    dot_prod = np.sum(ref * est)
    est_energy = np.sum(est ** 2)
    scale = dot_prod / (est_energy + eps)
    est_scaled = scale * est

    # SDR Calculation
    numerator = np.sum(ref ** 2)
    denominator = np.sum((ref - est_scaled) ** 2)
    sdr = 10 * np.log10(numerator / (denominator + eps))
    return sdr

def load_audio(path):
    data, sr = sf.read(path)
    # ステレオ(2ch)の場合はモノラル(1ch)に平均化して計算するのが一般的
    if len(data.shape) > 1:
        data = data.mean(axis=1)
    return data

# ==========================================
# メイン処理
# ==========================================

def main(m1, m2, t, w1, w2):
    # Model A のファイルを基準にリストアップ
    search_path = os.path.join(m1, "*.wav")
    
    # 数値順ソート
    try:
        all_files = sorted(glob.glob(search_path), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    except ValueError:
        all_files = sorted(glob.glob(search_path))

    filenames = [os.path.basename(f) for f in all_files]
    
    print(f"処理対象: {len(filenames)} 件")
    print(f"設定ウエイト: A={w1}, B={w2}")

    sdr_results = []

    # ループ処理
    for filename in tqdm(filenames, desc="Calc SDR (No Save)"):
        path_gt = os.path.join(t, filename)
        path_a  = os.path.join(m1, filename)
        path_b  = os.path.join(m2, filename)

        # 全てのファイルが揃っているか確認
        if not (os.path.exists(path_gt) and os.path.exists(path_b)):
            # tqdm.write(f"Skip: ファイル不足 {filename}")
            continue

        try:
            # 1. メモリへの読み込み
            wav_gt = load_audio(path_gt)
            wav_a  = load_audio(path_a)
            wav_b  = load_audio(path_b)

            # 2. 長さ合わせ (最短に合わせる)
            min_len = min(len(wav_gt), len(wav_a), len(wav_b))
            wav_gt = wav_gt[:min_len]
            wav_a  = wav_a[:min_len]
            wav_b  = wav_b[:min_len]

            # 3. ★ オンメモリでアンサンブル (保存しない)
            # ここで変数 mixed_wav を作るだけ。ファイル書き込みはしません。
            mixed_wav = (wav_a * w1) + (wav_b * w2)

            # 4. SDR計算
            sdr = compute_sdr(wav_gt, mixed_wav)
            sdr_results.append(sdr)

        except Exception as e:
            tqdm.write(f"Error {filename}: {e}")

    # 結果表示
    if sdr_results:
        mean_sdr = np.mean(sdr_results)
        median_sdr = np.median(sdr_results)
        
        print("\n" + "="*40)
        print("★ 最終評価結果 (保存なし)")
        print("-" * 40)
        print(f"Data Count : {len(sdr_results)}")
        print(f"Mean SDR   : {mean_sdr:.4f} dB")
        print(f"Median SDR : {median_sdr:.4f} dB")
        print("="*40)
    else:
        print("計算可能なデータがありませんでした。パスを確認してください。")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="フォルダ一括処理(数値順WAV・先頭100件)")
    parser.add_argument("--modela", "-m1", required=True, help="Model A フォルダパス")
    parser.add_argument("--modelb", "-m2", required=True, help="Model B フォルダパス")
    parser.add_argument("--testdata", "-t", required=True, help="正解データフォルダパス")
    parser.add_argument("--weight1", "-w1", required=True, type=float, help="Model A の重み")
    parser.add_argument("--weight2", "-w2", required=True, type=float, help="Model B の重み")

    args = parser.parse_args()  

    main(args.modela, args.modelb, args.testdata, args.weight1, args.weight2)