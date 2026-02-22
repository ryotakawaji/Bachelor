import numpy as np
import torch
import os
import argparse
import soundfile as sf

from demucs.states import load_model
from demucs.apply import apply_model
from time import time
import librosa

import demucs.htdemucs
import fractions

if __name__ == '__main__':
    start_time = time()

    m = argparse.ArgumentParser()
    m.add_argument("--input_audio", "-i", nargs='+', type=str, help="Input audio location. You can provide multiple files at once", required=True)
    m.add_argument("--output_folder", "-r", type=str, help="Output audio folder", required=True)
    m.add_argument("--cpu", action='store_true', help="Choose CPU instead of GPU for processing. Can be very slow.")
    m.add_argument("--high_quality", action='store_true', help="Use 3 checkpoints. Will be 3 times slower.")

    options = m.parse_args().__dict__
    print(options)
    print("Options: ".format(options))
    for el in options:
        print('{}: {}'.format(el, options[el]))
    #predict_with_model(options)
    print('Time: {:.0f} sec'.format(time() - start_time))
    print('Presented by https://mvsep.com')