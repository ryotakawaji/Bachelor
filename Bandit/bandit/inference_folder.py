import glob
import os.path
import shutil
import warnings
from typing import List, Optional, Dict, Union

import numpy as np
import pytorch_lightning as pl
import torch
import torchaudio as ta
from tqdm import tqdm  # プログレスバー用

from core import LightningSystem
from utils.config import read_nested_yaml
from time import time
import re

torch.set_float32_matmul_precision("medium")

def inference(
        #ckpt_path: str,
        file_path: str,  # ファイルパス または フォルダパス
        #model_name: str,
        model_name: Optional[str] = None,
        output_dir: Optional[str] = None,
        include_track_name: Optional[bool] = None,
        get_residual: bool = False,
        get_no_vox_combinations: bool = False,
        channel_filter: Optional[Union[int, List[int]]] = None,
) -> None:

    # -------------------------------------------------
    # 1. モデルの準備（ここは1回だけ実行）
    # -------------------------------------------------
    #ckpt_path = "dnr-3s-mus64-l1snr.ckpt"
    ckpt_path = "workspace/dnr-3s-mus64-l1snr.ckpt"
    if os.path.isdir(ckpt_path):
        ckpt_dir = ckpt_path
        if os.path.exists(os.path.join(ckpt_path, "checkpoints", "last.ckpt")):
            ckpt = os.path.join(ckpt_path, "checkpoints", "last.ckpt")
        else:
            ckpts = glob.glob(os.path.join(ckpt_path, "checkpoints", "*.ckpt"))
            epochs = [int(os.path.basename(c).split("-")[0].split("=")[-1]) for
                      c in ckpts]
            max_epochs = np.argmax(epochs)
            ckpt = ckpts[max_epochs]
    else:
        ckpt_dir = os.path.dirname(os.path.dirname(ckpt_path))
        ckpt = ckpt_path

    config: Dict = read_nested_yaml(os.path.join(ckpt_dir, "workspace/hparams.yaml"))
    #config: Dict = read_nested_yaml(os.path.join(ckpt_dir, "hparams.yaml"))
    
    # pprint(config) # 表示がうるさいのでオフ

    pl.seed_everything(seed=config["seed"], workers=True)

    # GPUチェック
    cuda_available = torch.cuda.is_available()
    map_location = None if cuda_available else torch.device('cpu')

    print("Loading model...")
    model: LightningSystem = LightningSystem.load_from_checkpoint(
            ckpt,
            config=config["system"],
            map_location=map_location
    )
    
    # 出力先の設定
    if output_dir is None:
        # 指定がなければ入力フォルダの横に作成（デフォルト挙動）
        output_dir = "separated_results"
    
    model.set_predict_output_path(output_dir)

    # Faderの準備
    model.fader.__init__(  # type: ignore[misc]
            **config["system"]["inference"]["fader"]["kwargs"]
    )
    model.fader.to(model.device)  # type: ignore[arg-type]
    model.eval()

    # -------------------------------------------------
    # 2. 入力が「ファイル」か「フォルダ」か判定してリスト化
    # -------------------------------------------------
    if os.path.isdir(file_path):
        # フォルダなら中のwavファイルを全て取得
        print(f"Input is a directory. Scanning for .wav files in {file_path}...")
        files = sorted(glob.glob(os.path.join(file_path, "*.wav")))
        if not files:
            print("No .wav files found in the directory!")
            return

        # ▼▼▼ 修正: ファイル名に含まれる数字を基準にソートする関数 ▼▼▼
        def numerical_sort_key(f):
            # ファイル名から数字部分を探し出し、整数(int)に変換して返す
            # 例: "database/10.wav" -> 10
            numbers = re.findall(r'\d+', os.path.basename(f))
            if numbers:
                return int(numbers[0])
            return 0 # 数字がない場合は先頭へ

        # 数字順に並び替え（1, 2, ... 10）
        files.sort(key=numerical_sort_key)
        
        # 先頭の50個を取得
        files = files[:973]
    print(f"Found {len(files)} files to process.")

    # -------------------------------------------------
    # 3. ループ処理開始（ファイルごとに実行）
    # -------------------------------------------------
    # 移動対象のステム名
    #target_stems = ["speech", "music", "effects"]
    target_stems = ["music", "effects"]

    for current_file in tqdm(files, desc="Processing"):

        base_filename = os.path.basename(current_file).split(".")[0]
        
        # 必要なファイルが全て存在するかチェック
        skip_this_file = True
        for stem in target_stems:
            # 予想される出力パス: output_dir/music/filename.wav
            expected_output_path = os.path.join(output_dir, stem, f"{base_filename}.wav")
            
            # もし1つでもファイルが無ければ、スキップせずに実行する
            if not os.path.exists(expected_output_path):
                skip_this_file = False
                break
        
        if skip_this_file:
            # print(f"Skipping {base_filename} (Already exists)") # 詳細を見たい場合はコメントアウトを外す
            continue
        
        # 音声読み込み
        try:
            audio, fs = ta.load(current_file)
        except Exception as e:
            print(f"Error loading {current_file}: {e}")
            continue

        # リサンプリング
        if fs != config["system"]["model"]["kwargs"]["fs"]:
            audio = ta.functional.resample(
                    audio,
                    fs,
                    config["system"]["model"]["kwargs"]["fs"]
            )
            fs = config["system"]["model"]["kwargs"]["fs"]

        # トラック名は空にして自動フォルダ生成を抑制
        track_name = ""
        track = [track_name]

        # チャンネル処理（ステレオ対応）
        treat_batch_as_channels = False
        if channel_filter is not None:
            if isinstance(channel_filter, int):
                channel_filter = [channel_filter]
            audio = audio[channel_filter, :]

        in_channel_audio = audio.shape[0]
        in_channel_model = config["system"]["model"]["kwargs"]["in_channel"]

        if in_channel_audio != in_channel_model:
            if in_channel_audio == 1 and in_channel_model > 1:
                audio = audio.repeat(in_channel_model, 1)
            elif in_channel_audio > 1 and in_channel_model == 1:
                audio = audio[:, None, :]
                treat_batch_as_channels = True
                track = [track_name + f"_{i}" for i in range(in_channel_audio)]
            else:
                raise ValueError(f"Channel mismatch error")

        if in_channel_audio == 1 and in_channel_model == 1:
            audio = audio[None, ...]

        audio = audio.to(model.device)

        # 推論実行
        with torch.inference_mode():
            model.predict_step(
                    {
                            "audio": {"mixture": audio},
                            "track": track,
                    },
                    get_residual=get_residual,
                    get_no_vox_combinations=get_no_vox_combinations,
                    include_track_name=include_track_name,
                    treat_batch_as_channels=treat_batch_as_channels,
                    fs=fs,
            )

        # -------------------------------------------------
        # 4. ファイル整理（ステムごとのフォルダへ移動）
        # -------------------------------------------------
        #base_filename = os.path.basename(current_file).split(".")[0]
        
        # 一時出力フォルダ（ステレオなら_0ができる）
        temp_output_dir = os.path.join(output_dir, "_0")
        if not os.path.exists(temp_output_dir):
            temp_output_dir = output_dir

        

        for stem in target_stems:
            src_file = os.path.join(temp_output_dir, f"{stem}.wav")
            
            if os.path.exists(src_file):
                # 移動先: output_dir/speech/元のファイル名.wav
                dest_folder = os.path.join(output_dir, stem)
                os.makedirs(dest_folder, exist_ok=True)
                
                dest_file = os.path.join(dest_folder, f"{base_filename}.wav")
                
                # 移動（上書き）
                shutil.move(src_file, dest_file)

        # 一時フォルダのお片付け
        if os.path.exists(temp_output_dir) and temp_output_dir != output_dir:
            # もし中にまだ何か残っていても（residual等）、用済みなら消す場合はここを調整
            # 今回は空の場合のみ削除
            if not os.listdir(temp_output_dir):
                os.rmdir(temp_output_dir)

    print("All processing done!")

if __name__ == "__main__":
    import fire
    start_time = time()
    fire.Fire(inference)
    print('Time: {:.0f} sec'.format(time() - start_time))