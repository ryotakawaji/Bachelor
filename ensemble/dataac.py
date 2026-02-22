import os
import argparse

def check_dir(input):
    now = os.getcwd()
    print("現在の作業ディレクトリ:", now)

    dir_path = input

    os.chdir(input)
    print("現在の作業ディレクトリ:", os.getcwd())

    files = os.listdir(input)
    #print(files)

    for file in files:
        dir_path = os.path.join(input, file)
        os.chdir(dir_path)
        #print("現在の作業ディレクトリ:", os.getcwd())
        input_name = f"{os.path.basename(dir_path)}.wav"
        input_audio_path = os.path.join(dir_path, input_name) #数字.wavのフルパス取得
        print(f"処理ファイル: {input_audio_path}")
        os.chdir("..")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ファイル名変更機能付き音声分離ツール")
    parser.add_argument("--input", "-i", required=True, help="入力ディレクトリ")

    args = parser.parse_args()
    check_dir(args.input)