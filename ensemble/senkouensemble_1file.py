import os
import numpy as np
import soundfile as sf
import argparse

# ==========================================
# 関数定義
# ==========================================

def load_audio(path):
    data, sr = sf.read(path)
    return data, sr

def save_audio(path, data, sr):
    sf.write(path, data, sr)

# ==========================================
# メイン処理
# ==========================================

def main(input1, input2, input3, output, w1, w2, w3, name):
    # --- 重みの正規化処理 ---
    total_weight = w1 + w2 + w3
    if total_weight == 0:
        print("エラー: 重みの合計が0です。")
        return
    
    # 合計が1になるように再計算
    weight1 = w1 / total_weight
    weight2 = w2 / total_weight
    weight3 = w3 / total_weight

    # 出力ディレクトリ作成
    if not os.path.exists(output):
        os.makedirs(output, exist_ok=True)
    
    output_path = os.path.join(output, name)

    print(f"処理対象:\n  1: {input1}\n  2: {input2}\n  3: {input3}")
    print(f"入力された比率: {w1} : {w2} : {w3}")
    print(f"正規化後の重み: W1={weight1:.4f}, W2={weight2:.4f}, W3={weight3:.4f}")

    try:
        # 読み込み
        wav_a, sr_a = load_audio(input1)
        wav_b, sr_b = load_audio(input2)
        wav_c, sr_c = load_audio(input3)

        if not (sr_a == sr_b == sr_c):
            print(f"エラー: サンプリングレートが一致しません。({sr_a}, {sr_b}, {sr_c})")
            return

        # 長さ合わせ (最小の長さに合わせる)
        min_len = min(len(wav_a), len(wav_b), len(wav_c))
        wav_a = wav_a[:min_len]
        wav_b = wav_b[:min_len]
        wav_c = wav_c[:min_len]

        # ★ アンサンブル計算
        mixed_wav = (wav_a * weight1) + (wav_b * weight2) + (wav_c * weight3)

        # 保存
        save_audio(output_path, mixed_wav, sr_a)

    except Exception as e:
        print(f"エラー発生 {name}: {e}")

    print("\n" + "="*40)
    print("完了しました。")
    print(f"保存先: {output_path}")
    print("="*40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="重み自動正規化付き・3入力音声アンサンブルツール")
    parser.add_argument("--input1", "-i1", required=True)
    parser.add_argument("--input2", "-i2", required=True)
    parser.add_argument("--input3", "-i3", required=True)
    parser.add_argument("--output", "-o", default=".")
    parser.add_argument("--weight1", "-w1", type=float, default=1.0)
    parser.add_argument("--weight2", "-w2", type=float, default=1.0)
    parser.add_argument("--weight3", "-w3", type=float, default=1.0)
    parser.add_argument("--name", "-n", default="ensemble_output.wav")
    
    args = parser.parse_args()  

    main(args.input1, args.input2, args.input3, args.output, args.weight1, args.weight2, args.weight3, args.name)