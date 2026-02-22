# coding: utf-8
__author__ = 'https://github.com/ZFTurbo/'

import numpy as np
import torch
import os
import argparse
import soundfile as sf
import librosa
import demucs.htdemucs
import fractions
from demucs.states import load_model
from demucs.apply import apply_model
from time import time

# セキュリティ対策
torch.serialization.add_safe_globals([demucs.htdemucs.HTDemucs])
torch.serialization.add_safe_globals([fractions.Fraction])

if __name__ == '__main__':
    gpu_use = "0"
    print('GPU use: {}'.format(gpu_use))
    os.environ["CUDA_VISIBLE_DEVICES"] = "{}".format(gpu_use)

class Demucs4_SeparationModel:
    def __init__(self, options):
        if torch.cuda.is_available():
            device = 'cuda:0'
        else:
            device = 'cpu'
        if 'cpu' in options and options['cpu']:
            device = 'cpu'
        self.device = device

        self.model_list = ['97d170e1-dbb4db15.th']
        if 'high_quality' in options and options['high_quality']:
            print('Use 3 checkpoints!')
            self.model_list = [
                '97d170e1-a778de4a.th',
                '97d170e1-dbb4db15.th',
                '97d170e1-e41a5468.th'
            ]

        self.models = []
        models_folder = os.path.dirname(os.path.abspath(__file__)) + '/models/'
        if not os.path.isdir(models_folder):
            os.mkdir(models_folder)
        
        for model_name in self.model_list:
            model_path = models_folder + model_name
            if not os.path.isfile(model_path):
                remote_url = 'https://github.com/ZFTurbo/MVSEP-CDX23-Cinematic-Sound-Demixing/releases/download/v.1.0.0/' + model_name
                torch.hub.download_url_to_file(remote_url, model_path)
            model = load_model(model_path)
            model.to(device)
            self.models.append(model)

    def separate_music_file(self, mixed_sound_array, sample_rate, update_percent_func=None, current_file_number=0, total_files=0):
        audio = np.expand_dims(mixed_sound_array.T, axis=0)
        audio = torch.from_numpy(audio).type('torch.FloatTensor').to(self.device)

        all_out = []
        for model in self.models:
            out = apply_model(model, audio, shifts=1, overlap=0.8)[0].cpu().numpy()
            all_out.append(out)
        dnr_demucs = np.array(all_out).mean(axis=0)

        separated_music_arrays = {}
        output_sample_rates = {}
        
        separated_music_arrays['dialog'] = dnr_demucs[2].T
        output_sample_rates['dialog'] = sample_rate
        separated_music_arrays['music'] = dnr_demucs[0].T
        output_sample_rates['music'] = sample_rate
        separated_music_arrays['effect'] = dnr_demucs[1].T
        output_sample_rates['effect'] = sample_rate

        return separated_music_arrays, output_sample_rates


def predict_with_model(options):
    # パス周りのトラブルを防ぐため、フォルダパスも絶対パスに変換します
    input_folder = os.path.abspath(options['input_audio'])
    output_folder = os.path.abspath(options['output_folder'])

    print(f"Input Folder: {input_folder}")
    print(f"Output Folder: {output_folder}")

    if not os.path.isdir(input_folder):
        print(f'Error: Input folder not found: {input_folder}')
        return

    #os.makedirs(os.path.join(output_folder, 'dialogue'), exist_ok=True)
    #os.makedirs(os.path.join(output_folder, 'others'), exist_ok=True)
    os.makedirs(os.path.join(output_folder, 'music'), exist_ok=True)
    os.makedirs(os.path.join(output_folder, 'effect'), exist_ok=True)

    # --- 修正箇所: リスト作成時に確実にフルパスにする ---
    input_files = []
    file_names = os.listdir(input_folder)
    
    for fname in file_names:
        # ここでフォルダ名とファイル名を結合します
        full_path = os.path.join(input_folder, fname)
        
        if not fname.startswith('.') and os.path.isfile(full_path):
            input_files.append(full_path)

    if not input_files:
        print(f"No files found in {input_folder}")
        return

    def get_file_number(file_path):
        # ファイルパスからファイル名を取得し、拡張子を除く
        basename = os.path.basename(file_path)
        name_without_ext = os.path.splitext(basename)[0]
        try:
            # 数値に変換して返す
            return int(name_without_ext)
        except ValueError:
            # 数値ファイルでない場合は、非常に大きな数として扱い、リストの後ろに回す（あるいは無視する）
            return float('inf')
    
    input_files.sort(key=get_file_number)
    limit_count = 973
    input_files = input_files[:limit_count]
    print(f"Found {len(input_files)} files.")

    model = Demucs4_SeparationModel(options)
    update_percent_func = options.get('update_percent_func')

    for i, input_audio in enumerate(input_files):
        output_name = os.path.basename(input_audio)
        # --- ★追加: すでに結果ファイルがあるかチェック ---
        # dialoguetest フォルダの中に同名ファイルがあるか確認します
        expected_output = os.path.join(output_folder, 'music', output_name)
        #expected_output = os.path.join(output_folder, 'dialogue', output_name)
        
        if os.path.exists(expected_output):
            print(f'--------------------------------------------------')
            print(f'Skipping ({i+1}/{len(input_files)}): {output_name} (Already exists)')
            continue  # 次のファイルへスキップ
        # -----------------------------------------------

        print(f'--------------------------------------------------')
        print(f'Processing ({i+1}/{len(input_files)}): {os.path.basename(input_audio)}')
        
        # 読み込み処理
        try:
            # input_audio はフルパスになっているはずです
            audio, sr = librosa.load(input_audio, mono=False, sr=44100)
        except Exception as e:
            print(f"【読込エラー】スキップします: {e}")
            # ファイルが壊れている、パスがおかしい等の場合に止まらず次へ進みます
            continue

        if len(audio.shape) == 1:
            audio = np.stack([audio, audio], axis=0)
        
        print("Audio shape: {} Sample rate: {}".format(audio.shape, sr))
        
        result, sample_rates = model.separate_music_file(audio.T, sr, update_percent_func, i, len(input_files))
        
        """
        # Dialog保存
        save_path_dialog = os.path.join(output_folder, 'dialogue', output_name)
        sf.write(save_path_dialog, result['dialog'], sample_rates['dialog'], subtype='FLOAT')
        print(f'Saved dialog.wav: {save_path_dialog}')

        # Others保存
        inst2 = result['music'] + result['effect']
        save_path_others = os.path.join(output_folder, 'others', output_name)
        sf.write(save_path_others, inst2, sr, subtype='FLOAT')
        print(f'Saved others.wav: {save_path_others}')
        """
        # Music保存
        save_path_music = os.path.join(output_folder, 'music', output_name)
        sf.write(save_path_music, result['music'], sample_rates['music'], subtype='FLOAT')
        print(f'Saved music.wav: {save_path_music}')

        # Effect保存
        save_path_effect = os.path.join(output_folder, 'effect', output_name)
        sf.write(save_path_effect, result['effect'], sample_rates['effect'], subtype='FLOAT')
        print(f'Saved effect.wav: {save_path_effect}')
        

    if update_percent_func is not None:
        update_percent_func(100)


if __name__ == '__main__':
    start_time = time()

    m = argparse.ArgumentParser()
    m.add_argument("--input_audio", "-i", type=str, help="Input audio folder path", required=True)
    m.add_argument("--output_folder", "-r", type=str, help="Output audio folder", required=True)
    m.add_argument("--cpu", action='store_true', help="Choose CPU instead of GPU.")
    m.add_argument("--high_quality", action='store_true', help="Use 3 checkpoints.")

    options = m.parse_args().__dict__
    
    predict_with_model(options)
    
    print('Time: {:.0f} sec'.format(time() - start_time))
    print('Presented by https://mvsep.com')

#コメントアウトで抽出するステムを指定中