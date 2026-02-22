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
    return data, sr

def save_audio(path, data, sr):
    sf.write(path, data, sr)

def get_numeric_key(path):
    """ファイル名を数値としてソートするためのキー"""
    base = os.path.splitext(os.path.basename(path))[0]
    try:
        return int(base)
    except ValueError:
        return base

# ==========================================
# メイン処理
# ==========================================

def main(dir1, dir2, dir3, output, w1, w2, w3):
    # --- 重みの正規化処理 ---
    total_weight = w1 + w2 + w3
    if total_weight == 0:
        print("エラー: 重みの合計が0です。")
        return
    
    weight1 = w1 / total_weight
    weight2 = w2 / total_weight
    weight3 = w3 / total_weight

    # 出力ディレクトリ作成
    if not os.path.exists(output):
        os.makedirs(output, exist_ok=True)
        print(f"ディレクトリ作成: {output}")

    # フォルダ1のファイルを基準に、共通するファイルを抽出
    files1 = {os.path.basename(f) for f in glob.glob(os.path.join(dir1, "*.wav"))}
    files2 = {os.path.basename(f) for f in glob.glob(os.path.join(dir2, "*.wav"))}
    files3 = {os.path.basename(f) for f in glob.glob(os.path.join(dir3, "*.wav"))}

    # 3つのフォルダすべてに存在するファイル名のみ取得
    common_files = sorted(list(files1 & files2 & files3), key=lambda x: get_numeric_key(x))

    if not common_files:
        print("エラー: 3つのフォルダ間で共通するファイルが見つかりませんでした。")
        return

    print(f"処理対象ファイル数: {len(common_files)}")
    print(f"正規化後の重み: W1={weight1:.4f}, W2={weight2:.4f}, W3={weight3:.4f}")

    # ループ処理
    for filename in tqdm(common_files, desc="Ensembling"):
        path1 = os.path.join(dir1, filename)
        path2 = os.path.join(dir2, filename)
        path3 = os.path.join(dir3, filename)
        output_path = os.path.join(output, filename)

        try:
            # 読み込み
            wav_a, sr_a = load_audio(path1)
            wav_b, sr_b = load_audio(path2)
            wav_c, sr_c = load_audio(path3)

            # サンプリングレートの一致確認
            if not (sr_a == sr_b == sr_c):
                print(f"\n[警告] スキップ: SR不一致 {filename}")
                continue

            # 長さ合わせ (最小の長さに合わせる)
            min_len = min(len(wav_a), len(wav_b), len(wav_c))
            wav_a = wav_a[:min_len]
            wav_b = wav_b[:min_len]
            wav_c = wav_c[:min_len]

            # アンサンブル計算
            mixed_wav = (wav_a * weight1) + (wav_b * weight2) + (wav_c * weight3)

            # 保存
            save_audio(output_path, mixed_wav, sr_a)

        except Exception as e:
            print(f"\n[エラー] {filename}: {e}")

    print("\n" + "="*40)
    print(f"完了しました。全 {len(common_files)} ファイル")
    print(f"保存先フォルダ: {output}")
    print("="*40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3フォルダ・一括音声アンサンブルツール")
    parser.add_argument("--dir1", "-i1", required=True, help="入力フォルダ1")
    parser.add_argument("--dir2", "-i2", required=True, help="入力フォルダ2")
    parser.add_argument("--dir3", "-i3", required=True, help="入力フォルダ3")
    parser.add_argument("--output", "-o", default="ensemble_out", help="出力フォルダ")
    parser.add_argument("--weight1", "-w1", type=float, default=1.0)
    parser.add_argument("--weight2", "-w2", type=float, default=1.0)
    parser.add_argument("--weight3", "-w3", type=float, default=1.0)
    
    args = parser.parse_args()  

    main(args.dir1, args.dir2, args.dir3, args.output, 
         args.weight1, args.weight2, args.weight3)