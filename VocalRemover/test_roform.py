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
    model_filename = os.path.basename(model_path_full)
    
    # 入力ファイル名（拡張子なし）を取得（リネーム用）
    base_name = os.path.splitext(os.path.basename(input_audio_path))[0]

    # 出力フォルダ作成
    os.makedirs(output_dir1, exist_ok=True)
    os.makedirs(output_dir2, exist_ok=True)

    print(f"--- 処理開始 ---")
    print(f"モデル: {model_filename}")
    print(f"入力: {input_audio_path}")
    print(f"一時出力兼Vocals先: {output_dir1}")
    print(f"Inst出力先: {output_dir2}")

    # Separatorの初期化
    # output_dir=output_dir1 としているため、生成されたファイルはまずoutput_dir1に保存されます
    separator = Separator(
        log_level=logging.WARNING,
        model_file_dir=model_dir,
        output_dir=output_dir1, 
        output_format="wav"
    )

    # モデルロード
    # 重要: ckptファイル名は変更せずそのまま渡す必要があります
    separator.load_model(model_filename=model_filename)

    # 分離実行
    output_files = separator.separate(input_audio_path)
    
    print(f"--- リネーム・移動処理 ---")
    
    # 生成されたファイルをループしてリネーム・移動
    for file_path in output_files:
        filename = os.path.basename(file_path)
        
        # 【重要修正】ファイルの実体は output_dir1 の中にあるため、パスを結合して指定します
        source_path = os.path.join(output_dir1, filename)
        
        # 出力ファイル名に 'Vocals', 'Instrumental' が含まれているか判定
        is_vocals = "Vocals" in filename
        is_inst = "Instrumental" in filename

        # 移動先の決定
        final_path = ""
        should_keep = False
        
        if is_vocals:
            # Output1: Dialogue/Vocals
            new_name = f"{base_name}.wav"
            final_path = os.path.join(output_dir1, new_name)
            should_keep = (output_type in ["all", "vocals"])
            
        elif is_inst:
            # Output2: Music+SFX/Instrumental
            new_name = f"{base_name}.wav"
            final_path = os.path.join(output_dir2, new_name)
            should_keep = (output_type in ["all", "inst"])
            
        else:
            # その他のファイル（念のため）
            final_path = os.path.join(output_dir1, filename)
            should_keep = False

        # ファイル操作実行
        if should_keep:
            # 移動先に同名ファイルがあれば先に削除
            if os.path.exists(final_path):
                os.remove(final_path)
            
            # ソースファイルが存在するか確認してからリネーム
            if os.path.exists(source_path):
                os.rename(source_path, final_path)
                print(f"保存完了: {final_path}")
            else:
                print(f"エラー: 元ファイルが見つかりません: {source_path}")
        else:
            # 不要なファイルは削除
            if os.path.exists(source_path):
                os.remove(source_path)
            # print(f"削除（設定により保存せず）: {filename}")

    print(f"\n{op_name} 完了！\n")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="Roformer/MDX対応 音声分離ツール")
    parser.add_argument("--input", "-i", required=True, help="入力ファイルパス")
    parser.add_argument("--output1", "-o1", default=".", help="vocal(dialogue)出力フォルダ")
    parser.add_argument("--output2", "-o2", default=".", help="inst(others)出力フォルダ")
    parser.add_argument("--model", "-m", default="roformer", help="モデル指定: roformer, kim, hq, またはパス")
    parser.add_argument("--type", "-t", default="all", choices=["all", "vocals", "inst"], 
                        help="保存するファイル: all(両方), vocals(セリフのみ), inst(伴奏のみ)")

    args = parser.parse_args()

    # モデル選択ロジック
    model_path = ""
    op_name = ""

    if args.model == "roformer":
        # ダウンロードしたckptファイル名に合わせてください
        fname = "model_bs_roformer_ep_317_sdr_12.9755.ckpt" 
        model_path = os.path.join(script_dir, fname)
        op_name = "BS_Roformer"
    elif args.model == "kim":
        model_path = os.path.join(script_dir, "Kim_Vocal_1.onnx")
        op_name = "VR_Kim"
    elif args.model == "hq":
        model_path = os.path.join(script_dir, "UVR-MDX-NET-Inst_HQ_2.onnx")
        op_name = "VR_HQ"
    else:
        # 直接パスが指定された場合
        model_path = args.model
        op_name = "Custom_Model"

    # ファイル存在チェック
    if not os.path.exists(args.input):
        print(f"エラー: 入力ファイルが見つかりません: {args.input}")
    elif not os.path.exists(model_path):
        print(f"エラー: モデルファイルが見つかりません: {model_path}")
        print("※ Roformerを使用する場合、スクリプトと同じフォルダにckptファイルを置いてください。")
    else:
        separate_audio(args.input, args.output1, args.output2, model_path, op_name, args.type)