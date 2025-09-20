from flask import Flask, render_template, request, session, g
import numpy as np
import pandas as pd
import librosa
import os
import csv
import webbrowser
from threading import Timer

app = Flask(__name__)

num_mfcc = 100
num_mels = 128
num_chroma = 50

# CSV 文件路徑
csv_file_path = "extracted_features.csv"

@app.route('/', methods=['GET', 'POST'])
def home():

    if request.method == 'POST':
        # 上傳文件
        selected_file = request.files['audio_file']
        file_name = selected_file.filename

        # 獲取文件流
        file_stream = selected_file.stream
        file_stream.seek(0)

        # 提取音頻特徵
        X, sample_rate = librosa.load(file_stream, res_type='kaiser_fast')
        mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=num_mfcc).T, axis=0)
        mel_spectrogram = np.mean(librosa.feature.melspectrogram(y=X, sr=sample_rate, n_mels=num_mels).T, axis=0)
        chroma_features = np.mean(librosa.feature.chroma_stft(y=X, sr=sample_rate, n_chroma=num_chroma).T, axis=0)
        zcr = np.mean(librosa.feature.zero_crossing_rate(y=X).T, axis=0)
        spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=X, sr=sample_rate).T, axis=0)
        flatness = np.mean(librosa.feature.spectral_flatness(y=X).T, axis=0)
        features = np.concatenate((mfccs, mel_spectrogram, chroma_features, zcr, spectral_centroid, flatness))

        # 將特徵存入 CSV
        file_exists = os.path.isfile(csv_file_path)
        with open(csv_file_path, mode='a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            if not file_exists:
                # 如果文件不存在，寫入表頭
                header = [f"feature_{i}" for i in range(len(features))]
                header.append("file_name")
                writer.writerow(header)
            # 寫入特徵和文件名稱
            writer.writerow(list(features) + [file_name])

        # 返回結果
            file_label = f"檔案名稱: {file_name}"
            result_label = f"提取成功"

        return render_template('feature.html', file_label=file_label, result_label=result_label)
    else:
        # GET 請求時渲染初始頁面
        return render_template('feature.html')

# 打開瀏覽器
def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000")

# 啟動應用程式
if __name__ == "__main__":
    Timer(1, open_browser).start()  # 延遲 1 秒後打開瀏覽器
    app.run(debug=False)
