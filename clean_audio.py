import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import librosa
import numpy as np
import soundfile as sf
import noisereduce as nr
from scipy.signal import butter, filtfilt, medfilt
from tqdm import tqdm
import argparse

# Constants
TARGET_SR = 16000

def bandpass_filter(data, sr, low=80, high=7000, order=5):
    """
    Applies a Butterworth bandpass filter to keep frequencies relevant to human speech.
    """
    nyq = 0.5 * sr
    low = low / nyq
    high = high / nyq
    b, a = butter(order, [low, high], btype='band')
    y = filtfilt(b, a, data)
    return y

def rms_normalize(y, target_rms=0.05):
    """
    Normalizes audio to a consistent RMS loudness level (target_rms=0.05).
    """
    rms = np.sqrt(np.mean(y**2))
    if rms > 0:
        y = y * (target_rms / rms)
    # Prevent hard clipping if RMS pushes peaks past [-1, 1]
    return np.clip(y, -1.0, 1.0)

def enhance_audio(y, sr):
    """
    Applies a 6-stage pipeline of robust audio enhancement techniques.
    """
    # 1. Bandpass Filter (Keep Speech Frequencies safely away from extreme rumble/hiss)
    y = bandpass_filter(y, sr, low=80, high=7000)
    
    # 2. De-Clicking (Remove digital spikes and microphone pop crackles)
    y = medfilt(y, kernel_size=3)
    
    # 3. Two-Pass Noise Reduction
    # Pass A: Stationary Noise Reduction (removes constant AC/hum)
    try:
        y = nr.reduce_noise(y=y, sr=sr, stationary=True, prop_decrease=0.85)
    except Exception as e:
        print(f"Warning: Stationary noise reduction failed: {e}")

    # Pass B: Non-Stationary Noise Reduction (removes transient background noises)
    try:
        y = nr.reduce_noise(
            y=y, 
            sr=sr, 
            prop_decrease=0.85, 
            stationary=False, 
            n_std_thresh_stationary=1.5
        )
    except Exception as e:
        print(f"Warning: Non-stationary noise reduction failed: {e}")

    # 4. Aggressive Silence Trimming (snap bounding box accurately to the spoken word)
    y, _ = librosa.effects.trim(y, top_db=20)
    
    # 5. RMS Loudness Normalization (so embeddings encounter uniform signal power)
    y = rms_normalize(y)
    
    return y

def process_file(input_path, output_path):
    try:

        y, sr = librosa.load(input_path, sr=TARGET_SR, mono=True)

        y_clean = enhance_audio(y, sr)

        sf.write(output_path, y_clean, TARGET_SR)
        return True
    except Exception as e:
        print(f"Error processing {input_path}: {e}")
        return False

def process_directory(input_dir, output_dir):
    files_to_process = []
    
    # Collect all files first
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith(('.wav', '.mp3', '.opus', '.m4a', '.flac')):
                files_to_process.append(os.path.join(root, file))
    
    print(f"Found {len(files_to_process)} audio files.")
    
    success_count = 0
    for input_path in tqdm(files_to_process, desc="Cleaning Audio"):

        rel_path = os.path.relpath(input_path, input_dir)
        output_path = os.path.join(output_dir, rel_path)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        output_path = os.path.splitext(output_path)[0] + ".wav"
        
        if process_file(input_path, output_path):
            success_count += 1
            
    print(f"Processing complete. {success_count}/{len(files_to_process)} files successfully cleaned.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean and enhance audio files for phonological analysis.")
    parser.add_argument("--input", default="dataset", help="Input directory containing raw audio")
    parser.add_argument("--output", default="dataset_cleaned", help="Output directory for cleaned audio")
    
    args = parser.parse_args()
        
    if not os.path.exists(args.input):
        print(f"Error: Input directory '{args.input}' not found.")
    else:
        process_directory(args.input, args.output)
