#入力ファイル名＝出力ファイル名#出力フォルダをそれぞれ指定

import os
import argparse
import logging
from audio_separator.separator import Separator
from tqdm import tqdm  # 【変更1】ここに追加

# ログ設定
logging.basicConfig(level=logging.WARNING)

def access_to_data(input, output_dir1, output_dir2, model_path_full, op_name, output_type="all"):

     # パス処理
    model_path_full = os.path.abspath(model_path_full)
    model_dir = os.path.dirname(model_path_full)
    model_name = os.path.basename(model_path_full)
    output_name = op_name

    # 出力フォルダ作成
    if not os.path.exists(output_dir1):
        os.makedirs(output_dir1)
    if not os.path.exists(output_dir2):
        os.makedirs(output_dir2)
    

    tqdm.write(f"\n--- 処理開始 ---")
    tqdm.write(f"モデル: {model_name}")
    tqdm.write(f"セリフ出力先: {output_dir1}")
    tqdm.write(f"他出力先: {output_dir2}")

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

    #dir_path = input

    #os.chdir(input)
    #print("現在の作業ディレクトリa:", os.getcwd())#/mount
    maindir = os.getcwd()#/mount

    files = os.listdir(input)
    files.sort()
    #print(files)

    for file in tqdm(files, desc="全体進捗"):
        if not file.isdigit():
            # 数字じゃない場合は何もしないで次のループへ
            # 必要ならログ出力: tqdm.write(f"[Skip] 数字ではありません: {file}")
            continue
        #print(f"file: {file}")
        dir_path = os.path.join(input, file) #dir_path = tt/数字を取得
        #print(f"dir_path: {dir_path}")
        os.chdir(dir_path) #数字フォルダに移動
        #print("現在の作業ディレクトリ:", os.getcwd())#mount/tt/data/○○
        input_name = f"{os.path.basename(dir_path)}.wav" #input_name = 数字.wavを取得
        tqdm.write(f"入力ファイル名: {input_name}")
        input_audio_path = os.path.join(dir_path, input_name) #数字.wavのフルパス取得
        #print(f"処理ファイル: {input_audio_path}")

        #【追加】スキップ判定
        # 出力先にすでにファイルがあるか確認
        # separate_audio関数内での保存名は input_name (例: 001.wav) と同じになるため
        expected_output = os.path.join(output_dir1, input_name)
        
        if os.path.exists(expected_output):
            tqdm.write(f"[Skip] 既に存在します: {input_name}")
            # 重要: スキップする場合も、次のループのためにディレクトリを戻す必要がある
            os.chdir(model_dir) 
            continue

        """追加コンテンツ"""
        separate_audio(input_name, output_dir1, output_dir2, model_path_full, op_name, separator)

        os.chdir(model_dir) #ttフォルダに戻る
        #print("現在地b:", os.getcwd())#/mount/tt/data

def separate_audio(input_audio_path, output_dir1, output_dir2, model_path_full, op_name, separator):
    """
    音声を分離し、指定した名前で保存する関数
    output_type: "all" (両方), "vocals" (ボーカルのみ), "inst" (インストのみ)
    """

    # 元のディレクトリを保存
    original_dir = os.getcwd()
    #print(f"original_dir: {original_dir}")#/mount/tt/data/○○

    #ここまでが共通⇑ 消しちゃった

    #ここから下が個々で行われる⇓
    # 入力ファイル名（拡張子なし）を取得（リネーム用）
    test = "test"
    base_name = f"{os.path.basename(input_audio_path)}"
    #print(f"base_name: {base_name}")
    #print(f"入力: {input_audio_path}")

    # 分離実行（戻り値は保存されたファイルパスのリスト）
    output_files = separator.separate(input_audio_path)
    
    # 元のディレクトリに戻る
    os.chdir(original_dir)
    
    #print(f"\n--- リネーム処理 ---")
    
    # 生成されたファイルをループしてリネーム（または削除）
    for file_path in output_files:
        filename = os.path.basename(file_path)
        #print(f"filename: {filename}")
        
        # 保存したい新しい名前を決定
        #new_name = ""
        is_vocals = "Vocals" in filename
        is_inst = "Instrumental" in filename

        if is_vocals:
            # 映画における「Vocals」は「Dialogue（セリフ）」に相当します
            #new_name = f"{base_name}.wav"
            new_path = os.path.join(output_dir1, base_name)
            old_path = os.path.join(output_dir1, filename)
            os.rename(old_path, new_path)
            target_type = "vocals"
            tqdm.write(f"\n vocalOK!: {new_path}")
        elif is_inst:
            # 映画における「Instrumental」は「Music + SFX」に相当します
            #new_name = f"{base_name}.wav"
            new_path = os.path.join(output_dir2, base_name)
            old_path = os.path.join(output_dir1, filename)
            os.rename(old_path, new_path)
            target_type = "inst"
            tqdm.write(f"instOK!: {new_path}")
        else:
            # その他のファイル（念のため）
            new_name = filename
            target_type = "other"
    
    os.chdir(original_dir)
    #tqdm.write(f"現在地c: {os.getcwd()}")#/mount/tt/data/○○
    tqdm.write(f"--- 処理終了 ---\n")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    #default_model_path = os.path.join(script_dir, "Kim_Vocal_1.onnx")

    parser = argparse.ArgumentParser(description="ファイル名変更機能付き音声分離ツール")
    parser.add_argument("--input", "-i", required=True, help="入力フォルダパス")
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
        tqdm.write(f"エラー: 入力ファイルが見つかりません: {args.input}")
    elif not os.path.exists(args.model):
        tqdm.write(f"エラー: モデルファイルが見つかりません: {args.model}")
    else:
        access_to_data(args.input, args.output1, args.output2, args.model, m_name, args.type)

"""
Example:
    python ./test7_folder.py 
    --input tt/data データのパス
    --output1 /mount/tt/test/dialogue 保存先 絶対パス
    --output2 /mount/tt/test/others 保存先 絶対パス
    --model kim

これはtest7からの変更点
test7までは1ファイルのみの処理
フォルダ内のファイルアクセスを実装し、複数ファイル処理を可能に
モデルのロードや初期化は1回のみでループ外に移動
ファイル名もbasenameで一回で取得、出力名もbase_nameを使用
"""