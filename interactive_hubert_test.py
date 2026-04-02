
import os
import glob
import sys
import torch
import numpy as np
import soundfile as sf
import librosa

# Add current directory to path so we can import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from hubert_scoring import PhonologyScorer
    from clean_audio import enhance_audio
except ImportError:
    print("Error: Could not import required modules.")
    print("Make sure 'hubert_scoring.py' and 'clean_audio.py' are in this directory.")
    sys.exit(1)

def get_reference_files(word, dataset_base_path, reference_data_path=None):
    """
    Finds reference audio files for the given word.
    Checks reference_data/ first, then falls back to dataset_base_path.
    """
    # --- Try reference_data/ first (clean, correct-only utterances) ---
    if reference_data_path:
        for variant in [word, word.upper(), word.lower()]:
            ref_dir = os.path.join(reference_data_path, variant)
            if os.path.exists(ref_dir):
                ref_files = glob.glob(os.path.join(ref_dir, "*.wav"))
                if ref_files:
                    print(f"  Using reference_data: {len(ref_files)} files from {ref_dir}")
                    return ref_dir, ref_files

    # --- Fallback to dataset directory ---
    # Try exact match first
    word_dir = os.path.join(dataset_base_path, word)
    
    if not os.path.exists(word_dir):
        # Try uppercase
        word_dir = os.path.join(dataset_base_path, word.upper())
    
    if not os.path.exists(word_dir):
        # Try lowercase
        word_dir = os.path.join(dataset_base_path, word.lower())
        
    if not os.path.exists(word_dir):
        return None, None

    # Collect valid audio files
    # Exclude files marked as 'incorrect' for the reference
    all_files = glob.glob(os.path.join(word_dir, "*.wav"))
    reference_files = [f for f in all_files if "incorrect" not in os.path.basename(f).lower()]
    
    # Fallback if too few files
    if len(reference_files) < 3:
        reference_files = all_files

    return word_dir, reference_files

def main():
    print("--- HuBERT Interactive Model Tester ---")
    
    # Initialize model once
    try:
        scorer = PhonologyScorer()
    except Exception as e:
        print(f"Failed to initialize model: {e}")
        return

    # Reference data path (correct utterances only)
    project_root = os.path.dirname(os.path.abspath(__file__))
    reference_data = os.path.join(project_root, "reference_data")
    if not os.path.exists(reference_data):
        print(f"Note: reference_data/ not found at {reference_data}. Will use test dataset for references.")
        reference_data = None

    dataset_base = r"CustomDataset/cleaned_dataset"
    if not os.path.exists(dataset_base):
        print(f"Warning: Dataset path '{dataset_base}' not found.")
        dataset_base = input("Please enter the path to 'cleaned_dataset': ").strip().strip('"')

    while True:
        print("\n" + "="*50)
        word = input("Enter target WORD (or 'q' to quit): ").strip()
        if word.lower() == 'q':
            break
            
        # 1. Prepare Reference
        print(f"Looking for reference files for '{word}'...")
        word_dir, ref_files = get_reference_files(word, dataset_base, reference_data)
        
        if not ref_files or len(ref_files) == 0:
            print(f"Error: No reference files found for '{word}' in {dataset_base}")
            continue
            
        print(f"Found {len(ref_files)} reference files.")
        
        # Fit reference
        scorer.fit_reference(word.upper(), ref_files, remove_outliers=True)
        
        # 2. Process Input File
        while True:
            audio_path = input(f"\nEnter path to audio file for '{word}' (or 'back' to change word): ").strip().strip('"')
            
            if audio_path.lower() == 'back':
                break
                
            if not os.path.exists(audio_path):
                print("File not found. Please check the path.")
                continue
                
            print(f"Analyzing {os.path.basename(audio_path)}...")
            
            # --- PREPROCESSING ---
            temp_path = None
            try:
                print("  Applying audio enhancement (noise reduction, filtering)...")
                # Load and enhance
                y, sr = librosa.load(audio_path, sr=16000)
                y_clean = enhance_audio(y, sr)
                
                # Save to temp file
                temp_path = "temp_interactive_input.wav"
                sf.write(temp_path, y_clean, 16000)
                
                # Use the clean temp file for prediction
                prediction_path = temp_path
                
            except Exception as e:
                print(f"  Warning: Preprocessing failed ({e}). Using original file.")
                prediction_path = audio_path

            try:
                score, dist = scorer.predict_severity(prediction_path, word.upper())
                
                # Default threshold from hubert_scoring.py seems to be 60.0
                threshold = 40.0
                verdict = "INCORRECT" if score > threshold else "CORRECT"
                color = "\033[91m" if verdict == "INCORRECT" else "\033[92m" # Red or Green
                reset = "\033[0m"
                
                print(f"\nResults for {os.path.basename(audio_path)}:")
                print(f"  Distance: {dist:.4f}")
                print(f"  Score:    {score:.2f} / 100")
                print(f"  Verdict:  {color}{verdict}{reset} (Threshold: {threshold})")
                
            except Exception as e:
                print(f"Error extracting features: {e}")
            finally:
                # Cleanup temp file
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

if __name__ == "__main__":
    main()
