import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import spectrogram

def create_spectrogram(input_audio, output_image):
    # 音声ファイルの読み込み
    sample_rate, samples = wavfile.read(input_audio)
    
    # FFTをかけて周波数スペクトルを取得
    frequencies, times, spec = spectrogram(samples, fs=sample_rate)
    
    # スペクトログラム画像の描画
    plt.figure(figsize=(12, 8))
    Z = 10. * np.log10(spec)
    plt.imshow(Z, origin='lower', aspect='auto', cmap='viridis')
    plt.xlabel('Time')
    plt.ylabel('Frequency (Hz)')
    plt.colorbar(label='Intensity (dB)')
    plt.title('Spectrogram')
    
    # 画像として保存
    plt.tight_layout()
    plt.savefig(output_image)
    plt.close()
    
    print(f"スペクトログラム画像が {output_image} として保存されました。")

if __name__ == "__main__":
    input_audio = "output/Infinitywar/Infinitywartrailer_dialog.wav"  # 入力音声ファイル
    output_image = "Infinitywartrailer.png"  # 出力画像ファイル
    
    create_spectrogram(input_audio, output_image)