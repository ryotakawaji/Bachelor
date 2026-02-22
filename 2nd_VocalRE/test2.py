import os
from audio_separator.separator import Separator
import logging
import argparse

# ログ設定
logging.basicConfig(level=logging.INFO)

def separate_with_inst_model(input_audio_path, output_dir, model_path_full):
    
    # パスを絶対パスに変換（念のため）
    model_path_full = os.path.abspath(model_path_full)
    
    # パス処理
    model_dir = os.path.dirname(model_path_full)
    model_name = os.path.basename(model_path_full)

    print(f"モデルフォルダ: {model_dir}")
    print(f"モデルファイル名: {model_name}")
    print(f"出力先フォルダ: {output_dir}")

    # Separatorの初期化
    separator = Separator(
        log_level=logging.INFO,
        model_file_dir=model_dir,
        output_dir = output_dir,
        output_single_stem="instrumental"
    )

    # モデルロード（ファイル名を変更）
    separator.load_model(model_filename=model_name)

    # 分離実行
    output_files = separator.separate(input_audio_path)
    print(f"分離完了！保存されたファイル: {output_files}")

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_model_path = os.path.join(script_dir, "UVR-MDX-NET-Inst_HQ_2.onnx")
    parser = argparse.ArgumentParser(description="ONNXモデルを使用した音声分離ツール")

    parser.add_argument("--input", "-i", required=True, help="分離したい音声ファイルのパス")
    parser.add_argument("--output", "-o", default=".", help="出力先のフォルダパス")

    parser.add_argument("--model", "-m", default=default_model_path, help="使用するONNXモデルのパス")

    args = parser.parse_args()

    # 今回ダウンロードしたモデルを指定
    model_file = "./UVR-MDX-NET-Inst_HQ_2.onnx"
    
    # ファイルの存在確認
    if not os.path.exists(args.input):
        print(f"エラー: 入力ファイルが見つかりません: {args.input}")
    elif not os.path.exists(args.model):
        print(f"エラー: モデルファイルが見つかりません: {args.model}")
        print(f"(探索場所: {args.model})")
    else:
        separate_with_inst_model(args.input, args.output, args.model)
