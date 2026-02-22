import os
from audio_separator.separator import Separator
import logging

# ログ設定
logging.basicConfig(level=logging.INFO)

def separate_dialogue_with_onnx(input_audio_path, model_path_full):
    """
    指定されたONNXモデルを使って音声を分離する関数
    """
    # 1. モデルファイルがある「フォルダ」と「ファイル名」を分けます
    model_dir = os.path.dirname(model_path_full)
    model_name = os.path.basename(model_path_full)

    # フォルダが空（カレントディレクトリ）の場合の対応
    if model_dir == "":
        model_dir = os.getcwd()

    print(f"モデルフォルダ: {model_dir}")
    print(f"モデルファイル名: {model_name}")

    # 2. Separatorの初期化
    # model_file_dir にモデルがあるフォルダを指定します
    separator = Separator(
        log_level=logging.INFO,
        model_file_dir=model_dir,  # <--- ここでフォルダを指定
        #output_single_stem="vocals"
        output_single_stem="instrumental" 
    )

    # 3. モデルのロード
    # 引数名は model_filename が正解です
    separator.load_model(model_filename=model_name) # <--- ここを修正

    # 4. 分離の実行
    output_files = separator.separate(input_audio_path)
    
    print(f"分離完了！保存されたファイル: {output_files}")

if __name__ == "__main__":
    # 入力ファイル名
    input_file = "Infinitywartrailer.wav"       # 分離したい音声ファイル
    
    # ダウンロードしたONNXファイルのパス（絶対パスまたは相対パス）
    # 例: 同じフォルダにある場合
    model_file = "./Kim_Vocal_1.onnx"
    
    # ファイルが存在するか確認
    if not os.path.exists(model_file):
        print(f"エラー: モデルファイルが見つかりません: {model_file}")
    else:
        separate_dialogue_with_onnx(input_file, model_file)