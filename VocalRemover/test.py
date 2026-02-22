from audio_separator.separator import Separator
import logging

# ログレベルの設定（処理の進行状況を表示するため）
logging.basicConfig(level=logging.INFO)

def separate_dialogue_with_onnx(input_audio_path, model_path):
    """
    指定されたONNXモデルを使って音声を分離する関数
    """
    # Separatorの初期化
    # output_single_stem='vocals' とすることで、セリフ（ボーカル）部分のみを出力します
    separator = Separator(
        log_level=logging.INFO,
        output_single_stem="vocals"  # コンペの手法では「ボーカル＝セリフ」として扱います
    )

    # モデルのロード
    # ダウンロードしたONNXファイルのパスを指定します
    separator.load_model(model_path=model_path)

    # 分離の実行
    # 出力ファイル名が返ってきます
    output_files = separator.separate(input_audio_path)
    
    print(f"分離完了！保存されたファイル: {output_files}")

# --- 実行部分 ---
if __name__ == "__main__":
    # 入力ファイルとモデルパスを指定
    input_file = "Infinitywartrailer.wav"       # 分離したい音声ファイル
    
    # ここにダウンロードしたONNXファイルのパスを指定
    # 論文のNote 14にあるモデル
    model_file = "Kim_Vocal_1.onnx" 
    
    # 実行
    separate_dialogue_with_onnx(input_file, model_file)