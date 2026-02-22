#test_roform_limit50から変更
#入力フォルダ直下に数字wavファイルがある場合に適応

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
    tqdm.write(f"処理対象: 直下のWAVファイルを数値順に先頭limit_count件")

    # Separatorの初期化
    separator = Separator(
        log_level=logging.WARNING,
        model_file_dir=model_dir,
        output_dir=output_dir1, 
        output_format="wav"
    )

    # モデルロード
    separator.load_model(model_filename=model_filename)

    # 現在のディレクトリを保存
    script_start_dir = os.getcwd()

    # --- 【変更点】ファイルリスト取得とソート処理 ---
    # 入力フォルダ内の全ファイルを取得
    all_files = os.listdir(input_root)
    
    wav_files = []
    for f in all_files:
        # 拡張子がwav かつ ファイル名部分が数字であるものを抽出
        # (例: "1.wav" -> True, "test.wav" -> False)
        name, ext = os.path.splitext(f)
        if ext.lower() == ".wav" and name.isdigit():
            wav_files.append(f)

    # ファイル名の数字でソート (1.wav, 2.wav, 10.wav...)
    wav_files.sort(key=lambda x: int(os.path.splitext(x)[0]))

    # 先頭100件に絞る
    limit_count = 973
    #limit_count = 100
    target_files = wav_files[:limit_count]

    tqdm.write(f"検出WAV数: {len(wav_files)} -> 実行対象: {len(target_files)}件")

    # --- 【変更点】入力フォルダに移動して処理 ---
    # 直下のファイルを扱うため、入力ルートに移動してしまうと楽です
    os.chdir(input_root)

    for input_name in tqdm(target_files, desc="全体進捗"):
        
        # スキップ判定 (出力先に既に同名ファイルがあるか)
        expected_output = os.path.join(output_dir1, input_name)
        if os.path.exists(expected_output):
            tqdm.write(f"[Skip] 完了済み: {input_name}")
            continue

        # tqdm.write(f"処理中: {input_name}")

        # 分離関数の実行
        # (現在 input_root にいるので、ファイル名だけでアクセス可能)
        separate_audio(input_name, output_dir1, output_dir2, op_name, separator, output_type)

    # 処理が終わったら元の場所に戻る
    os.chdir(script_start_dir)

    print(f"dir1: {output_dir1}")
    print(f"dir2: {output_dir2}")
    tqdm.write(f"--- {limit_count}件の処理終了 ---\n")


def separate_audio(input_filename, output_dir1, output_dir2, op_name, separator, output_type="all"):
    """
    音声を分離し、指定した名前で保存する関数
    """
    base_name = input_filename 
    
    # 分離実行
    # Separatorは初期化時にoutput_dir1を指定しているので、そこにファイルが生成されます
    try:
        output_files = separator.separate(input_filename)
    except Exception as e:
        tqdm.write(f"Error processing {input_filename}: {e}")
        return
    
    # 生成されたファイルをループしてリネーム・移動
    for file_path in output_files:
        filename = os.path.basename(file_path)
        
        # パス結合（ファイルの実体は output_dir1 にあるはず）
        source_path = os.path.join(output_dir1, filename)

        is_vocals = "Vocals" in filename
        is_inst = "Instrumental" in filename

        target_path = ""
        should_keep = False

        # 保存ルールの決定
        if is_vocals:
            target_path = os.path.join(output_dir1, base_name)
            should_keep = (output_type in ["all", "vocals"])
        elif is_inst:
            target_path = os.path.join(output_dir2, base_name)
            should_keep = (output_type in ["all", "inst"])
        else:
            # その他のステム（ドラム等）が出た場合
            target_path = os.path.join(output_dir1, filename)
            should_keep = False

        # ファイル移動・削除処理
        if should_keep:
            if os.path.exists(target_path):
                os.remove(target_path)
            
            if os.path.exists(source_path):
                os.rename(source_path, target_path)
            else:
                # modelによってはoutput_filesのパスが異なる場合があるための保険
                if os.path.exists(file_path): 
                     os.rename(file_path, target_path)
        else:
            # 不要なファイルは削除
            if os.path.exists(source_path):
                os.remove(source_path)
            elif os.path.exists(file_path):
                os.remove(file_path)


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="フォルダ一括処理(数値順WAV・先頭100件)")
    parser.add_argument("--input", "-i", required=True, help="入力フォルダパス(中にwavが並んでいること)")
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
        model_path = args.model
        op_name = "Custom_Model"

    # 絶対パスに変換
    input_abs = os.path.abspath(args.input)
    output1_abs = os.path.abspath(args.output1)
    output2_abs = os.path.abspath(args.output2)

    if not os.path.exists(input_abs):
        tqdm.write(f"エラー: 入力フォルダが見つかりません: {input_abs}")
    elif not os.path.exists(model_path):
        tqdm.write(f"エラー: モデルファイルが見つかりません: {model_path}")
        tqdm.write("※ Roformerの場合はスクリプトと同じ場所にckptファイルを置いてください。")
    else:
        access_to_data(input_abs, output1_abs, output2_abs, model_path, op_name, args.type)