import tkinter as tk
from tkinter import scrolledtext
import threading
import serial
import pickle
import numpy as np
import librosa
from scipy.spatial.distance import euclidean
from fastdtw import fastdtw
import speech_recognition as sr
import time

# ======================
# CONFIG
# ======================
SERIAL_PORT = "COM5"   # Change to your STM32 port
BAUD_RATE = 9600
template_path = r"C:\samples\voice_commands\templates.pkl"  # Path to your trained templates

# ======================
# LOAD TRAINED TEMPLATES
# ======================
try:
    with open(template_path, "rb") as f:
        templates = pickle.load(f)
except FileNotFoundError:
    print(f" No template file found at {template_path}")
    exit(1)

# ======================
# SERIAL CONNECTION
# ======================
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    print(" Connected to STM32 on", SERIAL_PORT)
except Exception as e:
    print(" Serial not connected, running in simulation mode:", e)
    ser = None

# ======================
# FEATURE EXTRACTION
# ======================
def extract_features(audio_data, sr=16000):
    audio_trimmed, _ = librosa.effects.trim(audio_data, top_db=25)
    mfcc = librosa.feature.mfcc(y=audio_trimmed, sr=sr, n_mfcc=13, n_fft=512, hop_length=256)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    features = np.vstack([mfcc, mfcc_delta, mfcc_delta2]).T
    return features

# ======================
# VOICE RECOGNITION
# ======================
def recognize_with_dtw(audio, sample_rate=16000):
    audio_np = np.frombuffer(audio.get_raw_data(), dtype=np.int16).astype(np.float32) / 32768.0
    unknown_features = extract_features(audio_np, sr=sample_rate)

    best_score = float("inf")
    best_label = None

    for label, template_list in templates.items():
        for template in template_list:
            distance, _ = fastdtw(unknown_features, template, dist=euclidean)
            if distance < best_score:
                best_score = distance
                best_label = label

    print(f"🎤 Best match: {best_label} (score={best_score:.1f})")
    return best_label if best_score < 25000 else None

# ======================
# CONTROL FUNCTIONS
# ======================
def send_command(cmd):
    if ser is not None:
        ser.write(cmd.encode())
    else:
        print("SIMULATION:", cmd)
    log_event(f"Sent command: {cmd}")

def system_on():
    send_command("1")
    status_label.config(text=" SYSTEM ON", fg="green")

def system_off():
    send_command("0")
    status_label.config(text=" SYSTEM OFF", fg="red")

# ======================
# VOICE LISTENER THREAD
# ======================
def voice_listener():
    r = sr.Recognizer()
    mic = sr.Microphone()
    with mic as source:
        r.adjust_for_ambient_noise(source)

    while True:
        with mic as source:
            try:
                audio = r.listen(source, timeout=5, phrase_time_limit=2)
                command = recognize_with_dtw(audio)
                if command == "on":
                    system_on()
                elif command == "off":
                    system_off()
            except Exception as e:
                print("🎤 Error:", e)

# ======================
# SERIAL READER THREAD
# ======================
def serial_reader():
    while True:
        if ser is not None and ser.in_waiting:
            try:
                line = ser.readline().decode().strip()
                if line:
                    update_sensor_display(line)
                    log_event(f"STM32: {line}")
            except Exception as e:
                print(" Serial error:", e)
        time.sleep(0.1)

# ======================
# GUI UPDATERS
# ======================
def update_sensor_display(line):
    if line.startswith("TEMP:"):
        temp_label.config(text=f"🌡 Temp: {line.split(':')[1]} °C")
    elif line.startswith("LIGHT:"):
        light_label.config(text=f"💡 Light: {line.split(':')[1]}")
    elif line.startswith("OBJECT:"):
        dist = line.split(":")[1]
        if dist == "None":
            dist_label.config(text=" Object: None")
        else:
            dist_label.config(text=f" Object: {dist} cm")

def log_event(text):
    history_box.insert(tk.END, f"{time.strftime('%H:%M:%S')} - {text}\n")
    history_box.yview(tk.END)

# ======================
# GUI
# ======================
root = tk.Tk()
root.title("Voice + GUI Dashboard")
root.geometry("400x500")

status_label = tk.Label(root, text=" SYSTEM OFF", font=("Arial", 14), fg="red")
status_label.pack(pady=10)

# Buttons
btn_frame = tk.Frame(root)
btn_frame.pack(pady=5)
on_button = tk.Button(btn_frame, text="Turn ON", command=system_on, bg="green", fg="white", width=12, height=2)
on_button.grid(row=0, column=0, padx=5)
off_button = tk.Button(btn_frame, text="Turn OFF", command=system_off, bg="red", fg="white", width=12, height=2)
off_button.grid(row=0, column=1, padx=5)

# Sensor labels
temp_label = tk.Label(root, text=" Temp: -- °C", font=("Arial", 12))
temp_label.pack(pady=5)
light_label = tk.Label(root, text=" Light: --", font=("Arial", 12))
light_label.pack(pady=5)
dist_label = tk.Label(root, text=" Object: --", font=("Arial", 12))
dist_label.pack(pady=5)

# History box
history_box = scrolledtext.ScrolledText(root, width=45, height=12, wrap=tk.WORD)
history_box.pack(pady=10)

# ======================
# THREADS
# ======================
threading.Thread(target=voice_listener, daemon=True).start()
threading.Thread(target=serial_reader, daemon=True).start()

root.mainloop()