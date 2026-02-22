import glob
import os.path
import shutil
import warnings
from typing import List, Optional, Dict, Union

import numpy as np
import pytorch_lightning as pl
import torch
import torchaudio as ta
from tqdm import tqdm

from core import LightningSystem
from utils.config import read_nested_yaml
from time import time
# import re # ソート不要のため削除

torch.set_float32_matmul_precision("medium")

def inference(
        file_path: str,  # 単一の入力ファイルパス
        model_name: Optional[str] = None,
        output_dir: Optional[str] = None,
        include_track_name: Optional[bool] = None,
        get_residual: bool = False,
        get_no_vox_combinations: bool = False,
        channel_filter: Optional[Union[int, List[int]]] = None,
) -> None:

    # -------------------------------------------------
    # 1. モデルの準備
    # -------------------------------------------------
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
        # 指定がなければ入力ファイルの横に作成
        output_dir = os.path.join(os.path.dirname(file_path), "separated")
    
    # 出力ディレクトリを作成しておく
    os.makedirs(output_dir, exist_ok=True)
    
    model.set_predict_output_path(output_dir)

    # Faderの準備
    model.fader.__init__(  # type: ignore[misc]
            **config["system"]["inference"]["fader"]["kwargs"]
    )
    model.fader.to(model.device)
    model.eval()

    # -------------------------------------------------
    # 2. 入力設定（単一ファイルのみ）
    # -------------------------------------------------
    if not os.path.isfile(file_path):
        print(f"Error: Input file not found: {file_path}")
        return

    # リストにする（ループ処理をそのまま使うため）
    files = [file_path]
    print(f"Target file: {file_path}")

    # -------------------------------------------------
    # 3. 推論処理
    # -------------------------------------------------
    # 保存対象のステム名
    target_stems = ["music", "effects"]

    for current_file in tqdm(files, desc="Processing"):

        # ▼▼▼ スキップ判定（修正版） ▼▼▼
        # 出力ディレクトリ直下の music.wav / effects.wav をチェック
        skip_this_file = True
        for stem in target_stems:
            # 予想される出力パス: output_dir/music.wav
            expected_output_path = os.path.join(output_dir, f"{stem}.wav")
            
            if not os.path.exists(expected_output_path):
                skip_this_file = False
                break
        
        if skip_this_file:
            print(f"Skipping (Output files already exist in {output_dir})")
            continue
        # ▲▲▲▲▲▲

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

        # トラック名（自動生成抑制のため空文字）
        track_name = ""
        track = [track_name]

        # チャンネル処理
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
        # 4. ファイル整理（出力フォルダ直下にリネーム移動）
        # -------------------------------------------------
        
        # 一時出力フォルダ（ステレオなら_0ができる）
        temp_output_dir = os.path.join(output_dir, "_0")
        if not os.path.exists(temp_output_dir):
            temp_output_dir = output_dir

        for stem in target_stems:
            src_file = os.path.join(temp_output_dir, f"{stem}.wav")
            
            if os.path.exists(src_file):
                # ▼▼▼ 変更点: 指定フォルダ直下に music.wav / effects.wav として保存 ▼▼▼
                dest_file = os.path.join(output_dir, f"{stem}.wav")
                
                # 移動（上書き）
                shutil.move(src_file, dest_file)

        # 一時フォルダのお片付け
        if os.path.exists(temp_output_dir) and temp_output_dir != output_dir:
            if not os.listdir(temp_output_dir):
                os.rmdir(temp_output_dir)

    print("All processing done!")

if __name__ == "__main__":
    import fire
    start_time = time()
    fire.Fire(inference)
    print('Time: {:.0f} sec'.format(time() - start_time))