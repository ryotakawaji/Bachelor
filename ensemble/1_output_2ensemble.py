import os
import glob
import numpy as np
import soundfile as sf
import argparse
from tqdm import tqdm


# ==========================================
# 関数定義
# ==========================================

def load_audio(path):
    data, sr = sf.read(path)
    # チャンネル数が異なる場合の処理（基本はそのまま返す）
    return data, sr

def save_audio(path, data, sr):
    sf.write(path, data, sr)

# ==========================================
# メイン処理
# ==========================================

def main(input1, input2, output, weight1, weight2, name):
    # ==========================================
    # 設定エリア
    # ==========================================

    NUM_SAMPLES = 973
    # ★ 決定したウエイト (合計が 1.0 になるように設定するのが一般的です)
    WEIGHT_A = weight1  # Model A の比率
    WEIGHT_B = weight2  # Model B の比率

    # ★ 入力ディレクトリ (WAVファイルが入っている場所)
    MODEL_A_DIR = input1      # Model A
    print(f"入力1: {MODEL_A_DIR}")
    MODEL_B_DIR = input2 # Model B
    print(f"入力2: {MODEL_B_DIR}")

    # ★ 出力ディレクトリ (保存先)
    OUTPUT_DIR  = output
    # 出力ディレクトリ作成
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        print(f"ディレクトリ作成: {OUTPUT_DIR}")

    # Model A のファイルを基準にリストアップ
    search_path = os.path.join(MODEL_A_DIR, "*.wav")
    
    # 数値順にソート (1.wav, 2.wav...)
    try:
        all_files = sorted(glob.glob(search_path), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    except ValueError:
        all_files = sorted(glob.glob(search_path))

    target_files = all_files[:NUM_SAMPLES]
    filenames = [os.path.basename(f) for f in all_files]
    
    print(f"処理対象: {len(filenames)} 件")
    print(f"設定ウエイト: Model A = {WEIGHT_A}, Model B = {WEIGHT_B}")

    # ループ処理
    for filename in tqdm(filenames, desc="Ensembling"):
        path_a = os.path.join(MODEL_A_DIR, filename)
        path_b = os.path.join(MODEL_B_DIR, filename)
        filename = name
        output_path = os.path.join(OUTPUT_DIR, filename)

        # ペアが存在するか確認
        if not os.path.exists(path_b):
            print(f"警告: Model B にファイルがありません -> {filename} (スキップ)")
            continue

        try:
            # 読み込み
            wav_a, sr_a = load_audio(path_a)
            wav_b, sr_b = load_audio(path_b)

            # サンプリングレートの一致確認
            if sr_a != sr_b:
                print(f"エラー: サンプリングレートが異なります {filename}")
                continue

            # 長さ合わせ (短い方に合わせる)
            min_len = min(len(wav_a), len(wav_b))
            wav_a = wav_a[:min_len]
            wav_b = wav_b[:min_len]

            # ★ アンサンブル計算 (加重平均)
            # wav_a * 0.6 + wav_b * 0.4
            mixed_wav = (wav_a * WEIGHT_A) + (wav_b * WEIGHT_B)

            # 保存
            save_audio(output_path, mixed_wav, sr_a)

        except Exception as e:
            print(f"エラー発生 {filename}: {e}")

    print("\n" + "="*40)
    print("完了しました。")
    print(f"保存先: {OUTPUT_DIR}")
    print("="*40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ファイル名変更機能付き音声分離ツール")
    parser.add_argument("--input1", "-i1", required=True, help="入力ファイルパス")
    parser.add_argument("--input2", "-i2", required=True, help="入力ファイルパス")
    parser.add_argument("--output", "-o", default=".", help="vocal出力フォルダ")
    parser.add_argument("--weight1", "-w1", type=float, default=0.5, help="input1のウエイト")
    parser.add_argument("--weight2", "-w2", type=float, default=0.5, help="input2のウエイト")
    parser.add_argument("--name", "-n", default="", help="出力ファイル名")
    args = parser.parse_args()  

    main(args.input1, args.input2, args.output, args.weight1, args.weight2, args.name)