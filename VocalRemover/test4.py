import os
import argparse
import logging
from audio_separator.separator import Separator

# ログ設定
logging.basicConfig(level=logging.INFO)

def separate_dialogue_with_onnx(input_audio_path, output_dir, model_path_full):
    """
    指定されたONNXモデルを使って音声を分離する関数
    """
    # パスを絶対パスに変換（念のため）
    model_path_full = os.path.abspath(model_path_full)

    # 1. モデルファイルがある「フォルダ」と「ファイル名」を分けます
    model_dir = os.path.dirname(model_path_full)
    model_name = os.path.basename(model_path_full)

    print(f"モデルフォルダ: {model_dir}")
    print(f"モデルファイル名: {model_name}")
    print(f"出力先フォルダ: {output_dir}")

    # 出力フォルダが存在しない場合は作成する
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"フォルダを作成しました: {output_dir}")

    # 2. Separatorの初期化
    separator = Separator(
        log_level=logging.INFO,
        model_file_dir=model_dir,   # 自動取得したフォルダを指定
        output_dir=output_dir,
        output_single_stem="instrumental" 
    )

    # 3. モデルのロード
    separator.load_model(model_filename=model_name)

    # 4. 分離の実行
    output_files = separator.separate(input_audio_path)
    
    print(f"分離完了！保存されたファイル: {output_files}")

if __name__ == "__main__":
    # ▼▼▼ ここがDemucsと同じロジックです ▼▼▼
    # このスクリプト(test2.py)があるディレクトリの絶対パスを取得
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # デフォルトのモデルパスを、スクリプトと同じ場所にある "Kim_Vocal_1.onnx" に設定
    default_model_path = os.path.join(script_dir, "Kim_Vocal_1.onnx")
    # ▲▲▲▲▲▲

    # 引数のパーサーを作成
    parser = argparse.ArgumentParser(description="ONNXモデルを使用した音声分離ツール")

    parser.add_argument("--input", "-i", required=True, help="分離したい音声ファイルのパス")
    parser.add_argument("--output", "-o", default=".", help="出力先のフォルダパス")

    # デフォルト値を「自動計算したパス」に設定
    parser.add_argument("--model", "-m", default=default_model_path, help="使用するONNXモデルのパス")

    args = parser.parse_args()

    # ファイルの存在確認
    if not os.path.exists(args.input):
        print(f"エラー: 入力ファイルが見つかりません: {args.input}")
    elif not os.path.exists(args.model):
        print(f"エラー: モデルファイルが見つかりません: {args.model}")
        print(f"(探索場所: {args.model})")
    else:
        separate_dialogue_with_onnx(args.input, args.output, args.model)

"""
Example:
    python /workspace/test4.py 
    --input /workspace/Infinitywartrailer.wav 
    --output data/output
"""