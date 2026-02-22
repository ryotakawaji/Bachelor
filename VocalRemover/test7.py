#入力ファイル名＝出力ファイル名#出力フォルダをそれぞれ指定

import os
import argparse
import logging
from audio_separator.separator import Separator

# ログ設定
logging.basicConfig(level=logging.WARNING)

def separate_audio(input_audio_path, output_dir1, output_dir2, model_path_full, op_name, output_type="all"):
    """
    音声を分離し、指定した名前で保存する関数
    output_type: "all" (両方), "vocals" (ボーカルのみ), "inst" (インストのみ)
    """
    # パス処理
    model_path_full = os.path.abspath(model_path_full)
    model_dir = os.path.dirname(model_path_full)
    model_name = os.path.basename(model_path_full)
    output_name = op_name
    
    # 入力ファイル名（拡張子なし）を取得（リネーム用）
    base_name = os.path.splitext(os.path.basename(input_audio_path))[0]

    # 出力フォルダ作成
    if not os.path.exists(output_dir1):
        os.makedirs(output_dir1)
    if not os.path.exists(output_dir2):
        os.makedirs(output_dir2)

    print(f"--- 処理開始 ---")
    print(f"モデル: {model_name}")
    print(f"入力: {input_audio_path}")
    print(f"セリフ出力先: {output_dir1}")
    print(f"他出力先: {output_dir2}")

    # Separatorの初期化
    # output_single_stem はここでは指定せず、あとで必要なファイルだけ残します
    separator = Separator(
        log_level=logging.WARNING,
        model_file_dir=model_dir,
        output_dir=output_dir1,
        output_format="wav" # wavで保存（必要ならmp3などに変更可）
    )

    # モデルロード
    separator.load_model(model_filename=model_name)

    # 分離実行（戻り値は保存されたファイルパスのリスト）
    output_files = separator.separate(input_audio_path)
    
    #print(f"\n--- リネーム処理 ---")
    
    # 生成されたファイルをループしてリネーム（または削除）
    for file_path in output_files:
        filename = os.path.basename(file_path)
        
        # 保存したい新しい名前を決定
        new_name = ""
        is_vocals = "Vocals" in filename
        is_inst = "Instrumental" in filename

        if is_vocals:
            # 映画における「Vocals」は「Dialogue（セリフ）」に相当します
            new_name = f"{base_name}.wav"
            new_path = os.path.join(output_dir1, new_name)
            old_path = os.path.join(output_dir1, filename)
            os.rename(old_path, new_path)
            target_type = "vocals"
        elif is_inst:
            # 映画における「Instrumental」は「Music + SFX」に相当します
            new_name = f"{base_name}.wav"
            new_path = os.path.join(output_dir2, new_name)
            old_path = os.path.join(output_dir1, filename)
            os.rename(old_path, new_path)
            target_type = "inst"
        else:
            # その他のファイル（念のため）
            new_name = filename
            target_type = "other"

        # フルパス作成
        #old_path = os.path.join(output_dir1, filename)
        #new_path = os.path.join(output_dir1, new_name)

"""
        # ユーザーの指定に合わせて「保存」か「削除」かを決める
        should_keep = False
        if output_type == "all":
            should_keep = True
        elif output_type == "vocals" and is_vocals:
            should_keep = True
        elif output_type == "inst" and is_inst:
            should_keep = True

        if should_keep:
            # 既に同名ファイルがある場合は削除してからリネーム
            if os.path.exists(new_path):
                os.remove(new_path)
            os.rename(old_path, new_path)
            print(f"保存: {new_name}")
        else:
            # 不要なファイルは削除
            os.remove(old_path)
            print(f"削除（設定により保存せず）: {filename}")



    #print(f"op_name={op_name}")
    if op_name == "VR_HQ":
        print("\nVR_HQ完了！\n")
    elif op_name == "VR_Kim":
        print("\nVR_Kim完了！\n")
        """

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    #default_model_path = os.path.join(script_dir, "Kim_Vocal_1.onnx")

    parser = argparse.ArgumentParser(description="ファイル名変更機能付き音声分離ツール")
    parser.add_argument("--input", "-i", required=True, help="入力ファイルパス")
    parser.add_argument("--output1", "-o1", default=".", help="vocal出力フォルダ")
    parser.add_argument("--output2", "-o2", default=".", help="inst出力フォルダ")
    parser.add_argument("--model", "-m", required=True, help="モデルパス")
    
    # 保存する種類の選択オプションを追加
    parser.add_argument("--type", "-t", default="all", choices=["all", "vocals", "inst"], 
                        help="保存するファイル: all(両方), vocals(セリフのみ), inst(伴奏のみ)")

    args = parser.parse_args()
    if args.model == "kim":
        args.model = os.path.join(script_dir, "Kim_Vocal_1.onnx")
        m_name = "VR_Kim"
    elif args.model == "hq":
        args.model = os.path.join(script_dir, "UVR-MDX-NET-Inst_HQ_2.onnx")
        m_name = "VR_HQ"


    if not os.path.exists(args.input):
        print(f"エラー: 入力ファイルが見つかりません: {args.input}")
    elif not os.path.exists(args.model):
        print(f"エラー: モデルファイルが見つかりません: {args.model}")
    else:
        separate_audio(args.input, args.output1, args.output2, args.model, m_name, args.type)

"""
Example:
    python test7.py 
    --input ./ensemble/0_data/IWtrailer.wav 
    --output1 /VR_Kim/dialogue/ 
    --output2 /VR_Kim/others/  
    --type all
    --model kim/hq

これはtest6から命名法を変化
入力ファイル名＝出力ファイル名

出力の保存先を2つに指定
"""