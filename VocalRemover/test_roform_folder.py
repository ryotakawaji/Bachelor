import os
import argparse
import logging
from audio_separator.separator import Separator
from tqdm import tqdm

# ログ設定
logging.basicConfig(level=logging.WARNING)

def access_to_data(input_root, output_dir1, output_dir2, model_path_full, op_name, output_type="all"):
    # パス処理
    model_path_full = os.path.abspath(model_path_full)
    model_dir = os.path.dirname(model_path_full)
    model_filename = os.path.basename(model_path_full)

    # 出力フォルダ作成
    os.makedirs(output_dir1, exist_ok=True)
    os.makedirs(output_dir2, exist_ok=True)

    tqdm.write(f"\n--- 処理開始 ---")
    tqdm.write(f"モデル: {model_filename}")
    tqdm.write(f"入力ルート: {input_root}")
    tqdm.write(f"Dialogue出力: {output_dir1}")
    tqdm.write(f"Others出力: {output_dir2}")

    # Separatorの初期化 (ループの外で1回だけ行う)
    separator = Separator(
        log_level=logging.WARNING,
        model_file_dir=model_dir,
        output_dir=output_dir1, # 一時保存先としてdir1を使用
        output_format="wav"
    )

    # モデルロード
    separator.load_model(model_filename=model_filename)

    # 現在のディレクトリを保存（あとで戻れるように）
    script_start_dir = os.getcwd()

    # 入力フォルダ内のリスト取得
    files = os.listdir(input_root)
    files.sort()

    # サブフォルダ（数字フォルダ）を巡回
    for folder_name in tqdm(files, desc="全体進捗"):
        # 数字フォルダのみ対象にするロジック（必要なければ外してください）
        if not folder_name.isdigit():
            continue
        
        # サブフォルダへのフルパス
        current_sub_dir = os.path.join(input_root, folder_name)
        
        # フォルダの中へ移動（元のロジックを尊重）
        os.chdir(current_sub_dir)
        
        # 処理対象ファイル名の決定 (例: フォルダ名が '001' なら '001.wav' を探す)
        # ※フォルダ名とファイル名が一致している前提のロジックです
        input_name = f"{folder_name}.wav" 
        
        if not os.path.exists(input_name):
            # wavが見つからない場合はスキップ
            os.chdir(script_start_dir)
            continue

        # スキップ判定
        # 出力先にすでに同名ファイルがあるか確認
        expected_output = os.path.join(output_dir1, input_name)
        if os.path.exists(expected_output):
            tqdm.write(f"[Skip] 完了済み: {input_name}")
            os.chdir(script_start_dir)
            continue

        tqdm.write(f"処理中: {input_name}")

        # 分離関数の実行
        # ここでは input_name (ファイル名のみ) を渡しています（chdirしているため）
        separate_audio(input_name, output_dir1, output_dir2, op_name, separator, output_type)

        # 元の場所に戻る（次のループのため）
        os.chdir(script_start_dir)

    tqdm.write(f"--- 全処理終了 ---\n")


def separate_audio(input_filename, output_dir1, output_dir2, op_name, separator, output_type="all"):
    """
    音声を分離し、指定した名前で保存する関数
    """
    # 入力ファイル名（拡張子あり）: 例 '001.wav'
    base_name = input_filename 
    
    # 分離実行（戻り値は保存されたファイルパスのリスト）
    # input_filename はカレントディレクトリにある前提
    output_files = separator.separate(input_filename)
    
    # 生成されたファイルをループしてリネーム・移動
    for file_path in output_files:
        filename = os.path.basename(file_path)
        
        # 【重要修正】ファイルの実体は output_dir1 の中にあるため、パスを結合して指定
        source_path = os.path.join(output_dir1, filename)

        is_vocals = "Vocals" in filename
        is_inst = "Instrumental" in filename

        target_path = ""
        should_keep = False

        if is_vocals:
            # Output1: Dialogue
            target_path = os.path.join(output_dir1, base_name)
            should_keep = (output_type in ["all", "vocals"])
            
        elif is_inst:
            # Output2: Others
            target_path = os.path.join(output_dir2, base_name)
            should_keep = (output_type in ["all", "inst"])
            
        else:
            # その他
            target_path = os.path.join(output_dir1, filename)
            should_keep = False

        # ファイル移動・削除処理
        if should_keep:
            if os.path.exists(target_path):
                os.remove(target_path)
            
            if os.path.exists(source_path):
                os.rename(source_path, target_path)
                # tqdm.write(f"保存: {target_path}")
            else:
                tqdm.write(f"Error: ソースファイル消失: {source_path}")
        else:
            # 不要なファイルは削除
            if os.path.exists(source_path):
                os.remove(source_path)


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="フォルダ一括処理 音声分離ツール(Roformer対応)")
    parser.add_argument("--input", "-i", required=True, help="入力親フォルダパス (中に数字フォルダがある想定)")
    parser.add_argument("--output1", "-o1", default=".", help="vocal(dialogue)出力フォルダ")
    parser.add_argument("--output2", "-o2", default=".", help="inst(others)出力フォルダ")
    parser.add_argument("--model", "-m", default="roformer", help="モデル指定: roformer, kim, hq")
    parser.add_argument("--type", "-t", default="all", choices=["all", "vocals", "inst"], 
                        help="保存するファイルの種類")

    args = parser.parse_args()

    # モデル選択ロジック
    model_path = ""
    op_name = ""

    if args.model == "roformer":
        # ダウンロードしたckptファイル名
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
        # パス直接指定の場合
        model_path = args.model
        op_name = "Custom_Model"

    # 絶対パスに変換（chdirの影響を受けないようにするため）
    input_abs = os.path.abspath(args.input)
    output1_abs = os.path.abspath(args.output1)
    output2_abs = os.path.abspath(args.output2)

    if not os.path.exists(input_abs):
        tqdm.write(f"エラー: 入力フォルダが見つかりません: {input_abs}")
    elif not os.path.exists(model_path):
        tqdm.write(f"エラー: モデルファイルが見つかりません: {model_path}")
        tqdm.write("※ Roformerの場合はスクリプトと同じ場所にckptファイルを置いてください。")
    else:
        # access_to_data には絶対パスを渡す
        access_to_data(input_abs, output1_abs, output2_abs, model_path, op_name, args.type)