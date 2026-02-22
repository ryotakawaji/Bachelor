import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# 1. 音声ファイルを読み込む
audio_file = 'output/UVR_Kim/Kim_Vocal_HTDemucs_dialog.wav' # ファイルパスを適宜変更してください
y, sr = librosa.load(audio_file) # y: 音声信号, sr: サンプリングレート

# 例として、ノイズを生成して使用する
#sr = 22050 # サンプリングレート
#t = np.linspace(0, 5, int(sr*5)) # 5秒間の時間
#y = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 880 * t) + 0.1 * np.random.randn(len(t))

# 2. 短時間フーリエ変換（STFT）を実行
# Dは複素数の成分を持つため、その振幅（絶対値）でスペクトルを計算する
D = librosa.stft(y)
# スペクトログラムは振幅で表示されることが多いので、絶対値を取る
S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

# 3. スペクトログラムを表示する
plt.figure(figsize=(10, 4))
librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='log')
plt.colorbar(format='%+2.0f dB') # カラーバーを追加
plt.title('Spectrogram')
plt.tight_layout()
#plt.show()
plt.savefig("dialog")
plt.close()