import glob
import os.path
from pprint import pprint
import warnings

import numpy as np
import pytorch_lightning as pl
import torch

from core import LightningSystem
from utils.config import read_nested_yaml

torch.set_float32_matmul_precision("medium")
import torchaudio as ta
from typing import List, Optional, Dict, Union
from tqdm import tqdm

import shutil

def inference(
        #ckpt_path: str,
        file_path: str,
        #model_name: str,
        model_name: Optional[str] = None,
        output_dir: Optional[str] = None,
        include_track_name: Optional[bool] = None,
        get_residual: bool = False,
        get_no_vox_combinations: bool = False,
        channel_filter: Optional[Union[int, List[int]]] = None,
) -> None:

    ckpt_path = "dnr-3s-mus64-l1snr.ckpt"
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

    config: Dict = read_nested_yaml(os.path.join(ckpt_dir, "hparams.yaml"))

    #pprint(config)

    pl.seed_everything(seed=config["seed"], workers=True)

    '''if output_dir is None:
        output_dir = os.path.join(
                os.path.dirname(file_path)#,
                #"separated",
                #model_name
        )'''#出力ディレクトリは指定済み！

    cuda_available = torch.cuda.is_available()

    if cuda_available:
        map_location = None
    else:
        map_location = torch.device('cpu')

    model: LightningSystem = LightningSystem.load_from_checkpoint(
            ckpt,
            config=config["system"],
            map_location=map_location
    )
    model.set_predict_output_path(output_dir)

    # restore the fader to intended value
    model.fader.__init__(  # type: ignore[misc]
            **config["system"]["inference"]["fader"]["kwargs"]
    )
    model.fader.to(model.device)  # type: ignore[arg-type]
    model.eval()

    audio, fs = ta.load(file_path)

    if fs != config["system"]["model"]["kwargs"]["fs"]:
        audio = ta.functional.resample(
                audio,
                fs,
                config["system"]["model"]["kwargs"]["fs"]
        )
        fs = config["system"]["model"]["kwargs"]["fs"]

    #track_name = os.path.basename(file_path).split(".")[0]
    track_name = ""

    track = [track_name]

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
            raise ValueError(
                    f"Cannot handle in_channel_audio={in_channel_audio} "
                    f"and in_channel_model={in_channel_model}"
            )

    if in_channel_audio == 1 and in_channel_model == 1:
        audio = audio[None, ...]

    audio = audio.to(model.device)

    with torch.inference_mode():
        model.predict_step(
                {
                        "audio": {
                                "mixture": audio,
                        },
                        "track": track,
                },
                get_residual=get_residual,
                get_no_vox_combinations=get_no_vox_combinations,
                include_track_name=include_track_name,
                treat_batch_as_channels=treat_batch_as_channels,
                fs=fs,
        )
    # ---------------------------------------------------------
    # ▼▼▼ 追加：ステムごとにフォルダを分けて整理する処理 ▼▼▼
    
    # 1. 元のファイル名（拡張子なし）を取得（例: "movie"）
    base_filename = os.path.basename(file_path).split(".")[0]

    # 2. モデルが出力した一時的な場所を特定
    # ステレオ入力の場合 "_0" フォルダができている可能性が高い
    temp_output_dir = os.path.join(output_dir, "_0")
    if not os.path.exists(temp_output_dir):
        # "_0" がなければ直下に出力されているとみなす
        temp_output_dir = output_dir

    # 3. 移動させたいステムのリスト（yamlの定義と同じ名前である必要があります）
    target_stems = ["speech", "music", "effects"]

    print(f"--- Sorting output files for {base_filename} ---")

    for stem in target_stems:
        # 今あるファイル（例: output/_0/speech.wav）
        src_file = os.path.join(temp_output_dir, f"{stem}.wav")

        # ファイルが生成されているか確認
        if os.path.exists(src_file):
            # 移動先のフォルダ（例: output/speech/）
            dest_folder = os.path.join(output_dir, stem)
            os.makedirs(dest_folder, exist_ok=True)

            # 移動後のファイルパス（例: output/speech/movie.wav）
            # ※ここで「speech.wav」から「元の動画名.wav」にリネームします
            dest_file = os.path.join(dest_folder, f"{base_filename}.wav")

            # 移動実行（上書き許可）
            shutil.move(src_file, dest_file)
            print(f"Moved: {stem} -> {dest_file}")

    # 4. 空になった一時フォルダ（_0）があれば削除
    if os.path.exists(temp_output_dir) and temp_output_dir != output_dir:
        # 中身が空か確認
        if not os.listdir(temp_output_dir):
            os.rmdir(temp_output_dir)
            
    # ▲▲▲ 追加ここまで ▲▲▲
    # ---------------------------------------------------------

if __name__ == "__main__":
    import fire

    fire.Fire(inference)
