import librosa
import numpy as np
import pickle
import os
import sounddevice as sd

# === CONFIG ===
fs = 16000          # Sample rate
duration = 1        # Recording duration (sec)
num_samples = 12    # Recommended: 10–20 per command
template_path = r"C:\samples\voice_commands\templates.pkl"

# --- Feature Extraction ---
def extract_features(audio_data, sr=fs):
    """
    Extract MFCC + delta + delta-delta features
    """
    # Trim silence
    audio_trimmed, _ = librosa.effects.trim(audio_data, top_db=25)

    # MFCCs
    mfcc = librosa.feature.mfcc(y=audio_trimmed, sr=sr, n_mfcc=13, n_fft=512, hop_length=256)

    # Add deltas
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    # Stack features
    features = np.vstack([mfcc, mfcc_delta, mfcc_delta2]).T
    return features

# --- Recording Function ---
def record_samples(command_name, num_samples=10):
    """
    Records multiple audio samples for a given command
    """
    print(f"\n=== Recording {num_samples} samples for '{command_name}' ===")

    samples = []
    for i in range(num_samples):
        input(f"Press Enter to record sample {i+1}/{num_samples}...")
        print("Recording...")
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="float32")
        sd.wait()
        print("Recording done.")

        audio_data = recording.flatten()
        features = extract_features(audio_data)
        samples.append(features)
        print(f" Sample {i+1}/{num_samples} saved")

    return samples

# --- Main Training Script ---
if __name__ == "__main__":
    # Record ON command
    on_templates = record_samples("on", num_samples=num_samples)

    # Record OFF command
    off_templates = record_samples("off", num_samples=num_samples)

    # Save templates
    templates = {"on": on_templates, "off": off_templates}
    os.makedirs(os.path.dirname(template_path), exist_ok=True)

    try:
        with open(template_path, "wb") as f:
            pickle.dump(templates, f)
        print(f"\n Training complete! {num_samples} samples each for 'on' and 'off'.")
        print(f"Templates saved to: {template_path}")
    except Exception as e:
        print(f" Error saving templates: {e}")