import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.nn as nn
import librosa
from transformers import Wav2Vec2FeatureExtractor, HubertModel
import numpy as np
import os
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import glob

class PhonologyScorer:
    def __init__(self, model_name="facebook/hubert-base-ls960", device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading HuBERT model on {self.device}...")
        try:
            self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
            self.model = HubertModel.from_pretrained(model_name).to(self.device)
            self.model.eval()
        except Exception as e:
            print(f"Failed to load HuBERT: {e}")
            raise
            
        self.references = {}  #Storing reference centriod in this for now ^^ ps. hope i change it in the future , amen

    def preprocess(self, audio_path):
        """Load and preprocess audio to 16kHz mono using librosa"""
        try:
            # setting sample rate to 16k used by ber models ,  Hail merry
            waveform, sr = librosa.load(audio_path, sr=16000)
            return waveform
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            return None

    def get_embeddings(self, audio_paths):
        """
        Extract HuBERT embeddings for a list of files.
        Returns: numpy array of shape (num_files, hidden_dim)
        """
        waveforms = []
        valid_paths = []
        
        print(f"Extracting embeddings for {len(audio_paths)} files...")
        
        for path in audio_paths:
            w = self.preprocess(path)
            if w is not None:
                if w.size > 160: 
                    waveforms.append(w)
                    valid_paths.append(path)
                else:
                    print(f"Skipping {path}: too short")

        if not waveforms:
            print("No valid waveforms found.")
            return None

        # Process in batches to avoid OOM
        batch_size = 4
        all_embeddings = []
        
        for i in range(0, len(waveforms), batch_size):
            batch_waves = waveforms[i:i+batch_size]
            try:
                inputs = self.feature_extractor(
                    batch_waves, 
                    sampling_rate=16000, 
                    return_tensors="pt", 
                    padding=True,
                    max_length=16000*5, # 5 seconds max
                    truncation=True
                )
                
                input_values = inputs.input_values.to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(input_values)
                    # Mean pooling
                    emb = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
                    all_embeddings.append(emb)
            except Exception as e:
                print(f"Error processing batch {i} with model: {e}")

        if not all_embeddings:
            return None
            
        return np.vstack(all_embeddings)

    def fit_reference(self, word, reference_files, remove_outliers=True, outlier_percentile=90):
        """
        Compute and store the centroid embedding for a word.
        If remove_outliers is True, it filters out the furthest samples (likely mislabeled)
        before computing the final centroid.
        """
        print(f"Computing reference for '{word}' with {len(reference_files)} files...")
        embeddings = self.get_embeddings(reference_files)
        
        if embeddings is None:
            print(f"Could not compute reference for {word}: No embeddings.")
            return

        if not remove_outliers or len(embeddings) < 5:
            centroid = np.mean(embeddings, axis=0)
            self.references[word] = centroid
            print(f"Reference for '{word}' computed (Simple Mean).")
            return

        # --- OUTLIER REMOVAL LOGIC ---
        # 1. Calc initial centroid
        initial_centroid = np.mean(embeddings, axis=0)
        
        # 2. Calc distances to initial centroid
        sims = cosine_similarity(embeddings, initial_centroid.reshape(1, -1)).flatten()
        dists = 1 - sims
        
        # 3. Filter keep only the closest X%
        cutoff = np.percentile(dists, outlier_percentile)
        mask = dists <= cutoff
        
        refined_embeddings = embeddings[mask]
        print(f"Outlier Removal: Kept {len(refined_embeddings)}/{len(embeddings)} samples (percentile={outlier_percentile}).")
        
        # 4. Calc final centroid
        final_centroid = np.mean(refined_embeddings, axis=0)
        self.references[word] = final_centroid
        print(f"Reference for '{word}' computed (Refined).")

    def load_reference_dir(self, reference_dir, remove_outliers=True, outlier_percentile=90):
        """
        Scan a directory for word subfolders and fit references for each.
        Expected structure: reference_dir/WORD/*.wav
        """
        if not os.path.exists(reference_dir):
            print(f"Reference directory '{reference_dir}' not found.")
            return 0

        loaded = 0
        for word_folder in sorted(os.listdir(reference_dir)):
            word_path = os.path.join(reference_dir, word_folder)
            if not os.path.isdir(word_path):
                continue

            audio_files = glob.glob(os.path.join(word_path, "*.wav"))
            if not audio_files:
                continue

            word = word_folder.upper()
            self.fit_reference(word, audio_files, remove_outliers=remove_outliers,
                               outlier_percentile=outlier_percentile)
            loaded += 1

        print(f"Loaded references for {loaded} words from '{reference_dir}'.")
        return loaded

    def predict_severity(self, audio_path, word):
        """
        Returns a severity score (0-100).
        """
        if word not in self.references:
            # print(f"Word '{word}' not in references: {list(self.references.keys())}")
            return 0.0, 0.0
            
        input_emb = self.get_embeddings([audio_path])
        if input_emb is None:
            return 0.0, 0.0
            
        ref_centroid = self.references[word]
        
        sim = cosine_similarity(input_emb, ref_centroid.reshape(1, -1))[0][0]
        dist = 1 - sim
        
        # Scaling
        # Distance 0 -> Score 0
        # Distance 0.3 -> Score 100 (Stricter)
        
        score = (dist / 0.3) * 100
        score = np.clip(score, 0, 100)
        
        return score, dist

import argparse
import csv

def main():
    parser = argparse.ArgumentParser(description="Calculate phonological deviation severity using HuBERT.")
    parser.add_argument("--word", default="BATH", help="Target word to analyze")
    parser.add_argument("--dir", default=r"CustomDataset/cleaned_dataset/BATH", help="Directory containing audio files")
    parser.add_argument("--ref-dir", default=None, help="Directory with reference audio (e.g. reference_data/). If set, references are loaded from here instead of from --dir.")
    parser.add_argument("--output", default="severity_scores.csv", help="Output CSV file")
    parser.add_argument("--threshold", type=float, default=40.0, help="Score threshold for 'Incorrect' label")
    
    args = parser.parse_args()
    
    scorer = PhonologyScorer()
    
    dataset_dir = args.dir
    if not os.path.exists(dataset_dir):
        print(f"Directory {dataset_dir} not found.")
        return
        
    all_files = glob.glob(os.path.join(dataset_dir, "*.wav"))
    print(f"Total files in {dataset_dir}: {len(all_files)}")
    
    # --- Build Reference ---
    if args.ref_dir:
        # Use dedicated reference dataset
        ref_word_dir = os.path.join(args.ref_dir, args.word)
        if os.path.exists(ref_word_dir):
            candidate_reference_files = glob.glob(os.path.join(ref_word_dir, "*.wav"))
            print(f"Using reference_data: {len(candidate_reference_files)} files from {ref_word_dir}")
        else:
            print(f"Warning: {ref_word_dir} not found in ref-dir, falling back to test dataset.")
            candidate_reference_files = [f for f in all_files if "incorrect" not in f.lower()]
    else:
        # Fallback: use files from test dir that don't have 'incorrect' in name
        candidate_reference_files = [f for f in all_files if "incorrect" not in f.lower()]
    
    # If candidate pool is too small, fallback to everything
    if len(candidate_reference_files) < 3:
         print("Warning: Few 'correct' labelled files found. Using all files for initial reference.")
         candidate_reference_files = all_files
    
    print(f"Initial Candidate Reference Pool: {len(candidate_reference_files)} files")

    # 1. Build Refined Reference (removes outliers from the candidate pool)
    scorer.fit_reference(args.word, candidate_reference_files, remove_outliers=True)
    
    results = []
    
    print(f"\n--- Scoring All {len(all_files)} Files ---")
    
    # 2. Score Every Single File
    for f in all_files:
        score, dist = scorer.predict_severity(f, args.word)
        
        # Determine Labels
        # Original Label based on filename
        filename_label = "incorrect" if "incorrect" in f.lower() else "correct"
        
        # Predicted Label based on Score
        predicted_label = "incorrect" if score > args.threshold else "correct"
        
        # Print mismatch warnings
        if filename_label != predicted_label:
            print(f"[Mismatch] {os.path.basename(f)} | File says: {filename_label} -> Pred: {predicted_label} (Score: {score:.1f})")
        
        results.append({
            "filename": os.path.basename(f),
            "original_label": filename_label,
            "predicted_label": predicted_label,
            "score": score,
            "distance": dist
        })
        
    # Save to CSV
    with open(args.output, 'w', newline='') as csvfile:
        fieldnames = ['filename', 'original_label', 'predicted_label', 'score', 'distance']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)
            
    print(f"\nResults saved to {args.output}")
    print(f"Used Threshold: {args.threshold} (Score > {args.threshold} is Incorrect)")

if __name__ == "__main__":
    main()
