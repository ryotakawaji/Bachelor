import os
from audio_separator.separator import Separator
import logging

# ログ設定
logging.basicConfig(level=logging.INFO)

def separate_with_inst_model(input_audio_path, model_path_full):
    # パス処理
    model_dir = os.path.dirname(model_path_full)
    model_name = os.path.basename(model_path_full)
    if model_dir == "": model_dir = os.getcwd()

    # Separatorの初期化
    separator = Separator(
        log_level=logging.INFO,
        model_file_dir=model_dir,
        
        # 【重要】ZFTurboの再現（セリフ抽出）をする場合
        # このモデルは本来「インスト（BGM）」を抜くモデルですが、
        # "vocals" を指定すると、ライブラリが自動で「元音声 - インスト = セリフ」を計算してくれます。
        #output_single_stem="vocals" 
        
        # もし「音楽+効果音」の方を取り出したい場合は "instrumental" にします
        output_single_stem="instrumental"
    )

    # モデルロード（ファイル名を変更）
    print(f"モデル {model_name} を読み込み中...")
    separator.load_model(model_filename=model_name)

    # 分離実行
    output_files = separator.separate(input_audio_path)
    print(f"分離完了: {output_files}")

if __name__ == "__main__":
    input_file = "Infinitywartrailer.wav" 
    
    # 今回ダウンロードしたモデルを指定
    model_file = "./UVR-MDX-NET-Inst_HQ_2.onnx"
    
    if os.path.exists(model_file):
        separate_with_inst_model(input_file, model_file)
    else:
        print("モデルファイルが見つかりません")