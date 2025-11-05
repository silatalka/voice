import subprocess
import sys
import os

# --- Функция для установки модулей ---
def install_package(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# --- Проверка и установка модулей ---
required_packages = ["numpy", "matplotlib", "scipy", "pydub"]
for package in required_packages:
    try:
        __import__(package)
    except ImportError:
        print(f"Установка отсутствующего пакета: {package}")
        install_package(package)

# --- Импорт после установки ---
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from pydub import AudioSegment
from matplotlib.colors import LinearSegmentedColormap

# --- Папки ---
input_folder = "in"
output_folder = "out"
os.makedirs(output_folder, exist_ok=True)

# --- Поддерживаемые форматы ---
audio_formats = (".mp3", ".m4a", ".ogg", ".flac", ".wav")

# --- Конвертация в WAV ---
def convert_to_wav(file_path, wav_path):
    audio = AudioSegment.from_file(file_path)
    audio.export(wav_path, format="wav")

# --- Обработка файлов ---
for file_name in os.listdir(input_folder):
    if file_name.lower().endswith(audio_formats):
        base_name = os.path.splitext(file_name)[0]
        input_path = os.path.join(input_folder, file_name)
        wav_path = os.path.join(output_folder, f"{base_name}.wav")
        
        # Конвертация
        if not file_name.lower().endswith(".wav"):
            print(f"Конвертация {file_name} → {base_name}.wav")
            convert_to_wav(input_path, wav_path)
        else:
            wav_path = input_path
        
        # --- Чтение WAV ---
        samplerate, data = wavfile.read(wav_path)
        if len(data.shape) > 1:
            data = data[:, 0]  # первый канал
        data_norm = data / np.max(np.abs(data))  # нормализация
        
        # --- 1️⃣ Waveform в стиле DaVinci Resolve ---
        smoothed = gaussian_filter1d(data_norm, sigma=2)
        max_points = 5000
        step = max(1, len(smoothed) // max_points)
        x = np.linspace(0, 1, len(smoothed[::step]))
        y = smoothed[::step]
        
        # Градиент сверху вниз
        colors = [(218/255, 165/255, 32/255, 1), (23/255, 32/255, 52/255, 0.1)]
        cmap = LinearSegmentedColormap.from_list("waveform_grad", colors)
        
        waveform_file = os.path.join(output_folder, f"{base_name}_waveform.png")
        fig, ax = plt.subplots(figsize=(15, 4), facecolor='white')
        for i in range(len(x)-1):
            ax.fill_between([x[i], x[i+1]], [0,0], [y[i], y[i+1]], color=cmap(i/len(x)))
        ax.plot(x, y, color='#172034', linewidth=1)  # контур линии
        ax.set_ylim(0, 1.05)  # верхняя граница амплитуды
        ax.axis('off')
        plt.tight_layout()
        plt.savefig(waveform_file, dpi=300, facecolor='white')
        plt.close()
        
        # --- 2️⃣ Спектрограмма SVG с dB ---
        frequencies, times, Sxx = signal.spectrogram(data, samplerate, nperseg=2048, noverlap=1024)
        Sxx[Sxx == 0] = 1e-10
        Sxx_db = 10 * np.log10(Sxx)
        Sxx_db = np.clip(Sxx_db, a_min=-80, a_max=0)
        
        spectrogram_file = os.path.join(output_folder, f"{base_name}_spectrogram.svg")
        plt.figure(figsize=(12, 4))
        plt.imshow(Sxx_db, aspect='auto', origin='lower', cmap='viridis', vmin=-80, vmax=0)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(spectrogram_file, format='svg')
        plt.close()
        
        print(f"Готово: {file_name} → waveform PNG & spectrogram SVG")

print("Все файлы обработаны!")
