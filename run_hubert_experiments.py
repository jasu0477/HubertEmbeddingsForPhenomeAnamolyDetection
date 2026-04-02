"""
HuBERT Model Hyperparameter Experiment Runner
==============================================
Varies threshold, outlier_percentile, distance_scale, and max_length
one at a time, runs scoring on all 20 words, evaluates metrics, and
saves organized results with a comparison summary.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import csv
import glob
import time
import numpy as np
import pandas as pd
import torch
from datetime import datetime
from sklearn.metrics import f1_score, accuracy_score, classification_report

# ---------------------------------------------------------------------------
# Add project root so we can import from hubert_scoring
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from hubert_scoring import PhonologyScorer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATASET_BASE = os.path.join(PROJECT_ROOT, "CustomDataset", "cleaned_dataset")
REFERENCE_BASE = os.path.join(PROJECT_ROOT, "reference_data")
RESULTS_BASE = os.path.join(PROJECT_ROOT, "results")

WORDS = [
    "BATH", "BREAD", "CHURCH", "CLOCK", "CUP", "FEATHER", "FISHING",
    "HOUSE", "JUMPING", "LAMP", "MATCHES", "RABBIT", "RING", "SHOVEL",
    "SPOON", "STAR", "THUMB", "WAGON", "YELLOW", "ZIPPER"
]

# Baseline defaults
BASELINE = {
    "threshold": 40.0,
    "outlier_percentile": 90,
    "distance_scale": 0.3,
    "max_length_sec": 5,
}

# Experiment grids (one param varied at a time)
EXPERIMENTS = {
    "threshold": [30, 40, 50, 55, 60, 65, 70, 80],
    "outlier_percentile": [70, 80, 85, 90, 95, 100],
    "distance_scale": [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5],
    "max_length_sec": [3, 5, 7, 10],
}


# ---------------------------------------------------------------------------
# Modified scoring function (inline, no file‑level side effects)
# ---------------------------------------------------------------------------
def score_word(scorer, word, dataset_dir, threshold, distance_scale):
    """
    Score all audio files for a word. Returns list of result dicts.
    """
    all_files = glob.glob(os.path.join(dataset_dir, "*.wav"))
    if not all_files:
        print(f"  No files found in {dataset_dir}")
        return []

    results = []
    for f in all_files:
        input_emb = scorer.get_embeddings([f])
        if input_emb is None or word not in scorer.references:
            results.append({
                "filename": os.path.basename(f),
                "original_label": "incorrect" if "incorrect" in f.lower() else "correct",
                "predicted_label": "correct",
                "score": 0.0,
                "distance": 0.0,
            })
            continue

        ref_centroid = scorer.references[word]
        from sklearn.metrics.pairwise import cosine_similarity
        sim = cosine_similarity(input_emb, ref_centroid.reshape(1, -1))[0][0]
        dist = 1 - sim

        score = (dist / distance_scale) * 100
        score = np.clip(score, 0, 100)

        filename_label = "incorrect" if "incorrect" in f.lower() else "correct"
        predicted_label = "incorrect" if score > threshold else "correct"

        results.append({
            "filename": os.path.basename(f),
            "original_label": filename_label,
            "predicted_label": predicted_label,
            "score": float(score),
            "distance": float(dist),
        })

    return results


def save_scores_csv(results, output_path):
    """Save per-file scores to CSV."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="") as csvfile:
        fieldnames = ["filename", "original_label", "predicted_label", "score", "distance"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)


def evaluate_from_results(all_word_results):
    """
    Evaluate overall metrics from collected results across all words.
    Returns dict with accuracy, fpr, f1_macro, f1_correct, f1_incorrect.
    """
    all_y_true = []
    all_y_pred = []

    per_word_metrics = {}

    for word, results in all_word_results.items():
        if not results:
            continue
        y_true = [r["original_label"] for r in results]
        y_pred = [r["predicted_label"] for r in results]

        all_y_true.extend(y_true)
        all_y_pred.extend(y_pred)

        acc = accuracy_score(y_true, y_pred)

        # FPR: correct samples predicted as incorrect
        fp = sum(1 for t, p in zip(y_true, y_pred) if t == "correct" and p == "incorrect")
        tn = sum(1 for t, p in zip(y_true, y_pred) if t == "correct" and p == "correct")
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        unique_labels = set(y_true)
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        f1_correct = report.get("correct", {}).get("f1-score", float("nan"))
        f1_incorrect = report.get("incorrect", {}).get("f1-score", float("nan")) if "incorrect" in unique_labels else float("nan")

        if unique_labels == {"correct", "incorrect"}:
            f1_macro = f1_score(y_true, y_pred, average="macro")
        else:
            f1_macro = float("nan")

        per_word_metrics[word] = {
            "accuracy": acc, "fpr": fpr,
            "f1_macro": f1_macro, "f1_correct": f1_correct, "f1_incorrect": f1_incorrect,
        }

    # Overall
    if not all_y_true:
        return per_word_metrics, {}

    overall_acc = accuracy_score(all_y_true, all_y_pred)
    fp = sum(1 for t, p in zip(all_y_true, all_y_pred) if t == "correct" and p == "incorrect")
    tn = sum(1 for t, p in zip(all_y_true, all_y_pred) if t == "correct" and p == "correct")
    overall_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    overall_report = classification_report(all_y_true, all_y_pred, output_dict=True, zero_division=0)
    overall_f1_correct = overall_report.get("correct", {}).get("f1-score", float("nan"))
    overall_f1_incorrect = overall_report.get("incorrect", {}).get("f1-score", float("nan"))

    unique_overall = set(all_y_true)
    if unique_overall == {"correct", "incorrect"}:
        overall_f1_macro = f1_score(all_y_true, all_y_pred, average="macro")
    else:
        overall_f1_macro = float("nan")

    overall = {
        "accuracy": overall_acc, "fpr": overall_fpr,
        "f1_macro": overall_f1_macro, "f1_correct": overall_f1_correct,
        "f1_incorrect": overall_f1_incorrect,
    }

    return per_word_metrics, overall


def write_metrics_report(per_word, overall, filepath):
    """Write a human-readable metrics report."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        header = (
            f"{'Word':<20} {'Accuracy':<10} {'FPR':<10} "
            f"{'F1 (Macro)':<12} {'F1 (Correct)':<14} {'F1 (Incorrect)':<14}\n"
        )
        sep = "-" * 90 + "\n"
        f.write(header)
        f.write(sep)

        for word in sorted(per_word.keys()):
            m = per_word[word]
            def fmt(v):
                return f"{v:.4f}" if not (isinstance(v, float) and np.isnan(v)) else "N/A"
            f.write(
                f"{word:<20} {fmt(m['accuracy']):<10} {fmt(m['fpr']):<10} "
                f"{fmt(m['f1_macro']):<12} {fmt(m['f1_correct']):<14} {fmt(m['f1_incorrect']):<14}\n"
            )

        f.write(sep)
        if overall:
            def fmt(v):
                return f"{v:.4f}" if not (isinstance(v, float) and np.isnan(v)) else "N/A"
            f.write(
                f"{'OVERALL':<20} {fmt(overall['accuracy']):<10} {fmt(overall['fpr']):<10} "
                f"{fmt(overall['f1_macro']):<12} {fmt(overall['f1_correct']):<14} {fmt(overall['f1_incorrect']):<14}\n"
            )


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------
def run_single_experiment(scorer, config, run_dir):
    """
    Run scoring for all words with given config. Saves CSVs + metrics.
    Returns overall metrics dict.
    """
    threshold = config["threshold"]
    distance_scale = config["distance_scale"]
    outlier_percentile = config["outlier_percentile"]
    max_length_sec = config["max_length_sec"]

    # Update feature extractor max_length  (samples = sec * 16000)
    max_length_samples = int(max_length_sec * 16000)

    all_word_results = {}

    for word in WORDS:
        dataset_dir = os.path.join(DATASET_BASE, word)
        if not os.path.exists(dataset_dir):
            print(f"  Skipping {word}: directory not found")
            continue

        all_files = glob.glob(os.path.join(dataset_dir, "*.wav"))
        candidate_reference_files = [f for f in all_files if "incorrect" not in f.lower()]
        if len(candidate_reference_files) < 3:
            candidate_reference_files = all_files

        # Temporarily patch the feature extractor call to use our max_length
        original_get_embeddings = scorer.get_embeddings

        def patched_get_embeddings(audio_paths, _max_len=max_length_samples):
            """Patched to use experiment-specific max_length."""
            waveforms = []
            valid_paths = []
            for path in audio_paths:
                w = scorer.preprocess(path)
                if w is not None:
                    if w.size > 160:
                        waveforms.append(w)
                        valid_paths.append(path)

            if not waveforms:
                return None

            batch_size = 4
            all_embeddings = []
            for i in range(0, len(waveforms), batch_size):
                batch_waves = waveforms[i:i+batch_size]
                try:
                    inputs = scorer.feature_extractor(
                        batch_waves,
                        sampling_rate=16000,
                        return_tensors="pt",
                        padding=True,
                        max_length=_max_len,
                        truncation=True,
                    )
                    input_values = inputs.input_values.to(scorer.device)
                    with torch.no_grad():
                        outputs = scorer.model(input_values)
                        emb = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
                        all_embeddings.append(emb)
                except Exception as e:
                    print(f"    Error processing batch {i}: {e}")

            if not all_embeddings:
                return None
            return np.vstack(all_embeddings)

        scorer.get_embeddings = patched_get_embeddings

        prof_audio_map = {
            "BATH": "bath.mp3.mpeg",
            "BREAD": "bread.mp3.mpeg",
            "CHURCH": "church.mp3.mpeg",
            "CLOCK": "clock.mp3.mpeg",
            "CUP": "cup.mp3.mpeg",
            "FEATHER": "feather.mp3.mpeg",
            "FISHING": "fishing.mp3.mpeg",
            "HOUSE": "house.mp3.mpeg",
            "JUMPING": "jump.mp3.mpeg",
            "LAMP": "lamp.mp3.mpeg",
            "MATCHES": "match.mp3.mpeg",
            "RABBIT": "rabbit.mp3.mpeg",
            "RING": "ring.mp3.mpeg",
            "SHOVEL": "shovel.mp3.mpeg",
            "SPOON": "spoon.mp3.mpeg",
            "STAR": "star.mp3.mpeg",
            "THUMB": "thumb.mp3.mpeg",
            "WAGON": "wagon.mp3.mpeg",
            "YELLOW": "yellow.mp3.mpeg",
            "ZIPPER": "zipper.mp3.mpeg",
        }

        # Fit reference: prefer reference_data/ if available
        ref_word_dir = os.path.join(REFERENCE_BASE, word)
        ref_files_exist = os.path.exists(ref_word_dir) and glob.glob(os.path.join(ref_word_dir, "*.wav"))

        if config.get("use_professional_audio", False):
            prof_file = os.path.join(PROJECT_ROOT, "Professional_audio", prof_audio_map.get(word, f"{word.lower()}.mp3.mpeg"))
            if os.path.exists(prof_file):
                print(f"      Using professional audio reference for {word}")
                scorer.fit_reference(word, [prof_file], remove_outliers=False)
            elif ref_files_exist:
                ref_files = glob.glob(os.path.join(ref_word_dir, "*.wav"))
                print(f"      Using reference_data for {word} ({len(ref_files)} files)")
                scorer.fit_reference(word, ref_files,
                                     remove_outliers=(outlier_percentile < 100),
                                     outlier_percentile=outlier_percentile)
            else:
                print(f"      WARNING: Professional audio not found ({prof_file}), falling back to dataset.")
                scorer.fit_reference(word, candidate_reference_files,
                                     remove_outliers=(outlier_percentile < 100),
                                     outlier_percentile=outlier_percentile)
        elif ref_files_exist:
            ref_files = glob.glob(os.path.join(ref_word_dir, "*.wav"))
            print(f"      Using reference_data for {word} ({len(ref_files)} files)")
            scorer.fit_reference(word, ref_files,
                                 remove_outliers=(outlier_percentile < 100),
                                 outlier_percentile=outlier_percentile)
        else:
            scorer.fit_reference(word, candidate_reference_files,
                                 remove_outliers=(outlier_percentile < 100),
                                 outlier_percentile=outlier_percentile)

        # Score all files
        results = score_word(scorer, word, dataset_dir, threshold, distance_scale)

        # Save per-word CSV
        csv_path = os.path.join(run_dir, f"{word.lower()}_scores.csv")
        save_scores_csv(results, csv_path)

        all_word_results[word.lower()] = results

        # Restore original method
        scorer.get_embeddings = original_get_embeddings

    # Evaluate and save metrics
    per_word, overall = evaluate_from_results(all_word_results)
    metrics_path = os.path.join(run_dir, "metrics.txt")
    write_metrics_report(per_word, overall, metrics_path)

    return overall


def main():
    start_time = time.time()
    os.makedirs(RESULTS_BASE, exist_ok=True)

    print("=" * 70)
    print("HuBERT HYPERPARAMETER EXPERIMENT RUNNER")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Load model ONCE
    print("\nLoading HuBERT model (one-time)...")
    scorer = PhonologyScorer()

    # Collect all experiment results for comparison
    all_experiment_results = []

    # ----- EXPERIMENT 1: Threshold -----
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Varying Threshold")
    print("=" * 70)
    for thresh in EXPERIMENTS["threshold"]:
        config = {**BASELINE, "threshold": thresh}
        run_name = f"threshold_{thresh}"
        run_dir = os.path.join(RESULTS_BASE, run_name)
        print(f"\n--- Running: {run_name} ---")

        overall = run_single_experiment(scorer, config, run_dir)

        result_row = {
            "experiment": "threshold",
            "param_value": str(thresh),
            "config": f"threshold={thresh}",
            **{f"overall_{k}": v for k, v in overall.items()},
        }
        all_experiment_results.append(result_row)
        print(f"  Overall Accuracy: {overall.get('accuracy', 'N/A'):.4f}  |  "
              f"FPR: {overall.get('fpr', 'N/A'):.4f}  |  "
              f"F1 Macro: {overall.get('f1_macro', 'N/A'):.4f}")

    # ----- EXPERIMENT 2: Outlier Percentile -----
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Varying Outlier Percentile")
    print("=" * 70)
    for pct in EXPERIMENTS["outlier_percentile"]:
        config = {**BASELINE, "outlier_percentile": pct}
        run_name = f"outlier_pct_{pct}"
        run_dir = os.path.join(RESULTS_BASE, run_name)
        print(f"\n--- Running: {run_name} ---")

        # Clear cached references so centroid is recomputed
        scorer.references = {}
        overall = run_single_experiment(scorer, config, run_dir)

        result_row = {
            "experiment": "outlier_percentile",
            "param_value": str(pct),
            "config": f"outlier_pct={pct}",
            **{f"overall_{k}": v for k, v in overall.items()},
        }
        all_experiment_results.append(result_row)
        print(f"  Overall Accuracy: {overall.get('accuracy', 'N/A'):.4f}  |  "
              f"FPR: {overall.get('fpr', 'N/A'):.4f}  |  "
              f"F1 Macro: {overall.get('f1_macro', 'N/A'):.4f}")

    # ----- EXPERIMENT 3: Distance Scale -----
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Varying Distance Scale")
    print("=" * 70)
    for ds in EXPERIMENTS["distance_scale"]:
        config = {**BASELINE, "distance_scale": ds}
        run_name = f"dist_scale_{ds}"
        run_dir = os.path.join(RESULTS_BASE, run_name)
        print(f"\n--- Running: {run_name} ---")

        # Clear cached references to be consistent
        scorer.references = {}
        overall = run_single_experiment(scorer, config, run_dir)

        result_row = {
            "experiment": "distance_scale",
            "param_value": str(ds),
            "config": f"dist_scale={ds}",
            **{f"overall_{k}": v for k, v in overall.items()},
        }
        all_experiment_results.append(result_row)
        print(f"  Overall Accuracy: {overall.get('accuracy', 'N/A'):.4f}  |  "
              f"FPR: {overall.get('fpr', 'N/A'):.4f}  |  "
              f"F1 Macro: {overall.get('f1_macro', 'N/A'):.4f}")

    # ----- EXPERIMENT 4: Max Audio Length -----
    print("\n" + "=" * 70)
    print("EXPERIMENT 4: Varying Max Audio Length")
    print("=" * 70)
    for ml in EXPERIMENTS["max_length_sec"]:
        config = {**BASELINE, "max_length_sec": ml}
        run_name = f"max_len_{ml}s"
        run_dir = os.path.join(RESULTS_BASE, run_name)
        print(f"\n--- Running: {run_name} ---")

        # Clear cached references (embeddings change with max_length)
        scorer.references = {}
        overall = run_single_experiment(scorer, config, run_dir)

        result_row = {
            "experiment": "max_length",
            "param_value": f"{ml}s",
            "config": f"max_len={ml}s",
            **{f"overall_{k}": v for k, v in overall.items()},
        }
        all_experiment_results.append(result_row)
        print(f"  Overall Accuracy: {overall.get('accuracy', 'N/A'):.4f}  |  "
              f"FPR: {overall.get('fpr', 'N/A'):.4f}  |  "
              f"F1 Macro: {overall.get('f1_macro', 'N/A'):.4f}")

    # ----- COMPARISON SUMMARY -----
    print("\n" + "=" * 70)
    print("GENERATING COMPARISON SUMMARY")
    print("=" * 70)

    summary_csv_path = os.path.join(RESULTS_BASE, "comparison_summary.csv")
    fieldnames = [
        "experiment", "param_value", "config",
        "overall_accuracy", "overall_fpr", "overall_f1_macro",
        "overall_f1_correct", "overall_f1_incorrect",
    ]
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_experiment_results:
            writer.writerow(row)

    # ----- BEST CONFIG REPORT -----
    # Find best by each metric
    valid_results = [r for r in all_experiment_results if not np.isnan(r.get("overall_accuracy", float("nan")))]

    best_accuracy = max(valid_results, key=lambda x: x.get("overall_accuracy", 0))
    best_fpr = min(valid_results, key=lambda x: x.get("overall_fpr", 1))

    valid_f1 = [r for r in valid_results if not np.isnan(r.get("overall_f1_macro", float("nan")))]
    best_f1_macro = max(valid_f1, key=lambda x: x.get("overall_f1_macro", 0)) if valid_f1 else None

    best_report_path = os.path.join(RESULTS_BASE, "best_config_report.txt")
    with open(best_report_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("HUBERT HYPERPARAMETER EXPERIMENT - BEST CONFIGURATIONS\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 70 + "\n\n")

        f.write("BASELINE:\n")
        f.write(f"  threshold={BASELINE['threshold']}, outlier_pct={BASELINE['outlier_percentile']}, "
                f"dist_scale={BASELINE['distance_scale']}, max_len={BASELINE['max_length_sec']}s\n\n")

        f.write("-" * 70 + "\n")
        f.write("BEST BY ACCURACY:\n")
        f.write(f"  Config: {best_accuracy['config']}\n")
        f.write(f"  Accuracy:    {best_accuracy['overall_accuracy']:.4f}\n")
        f.write(f"  FPR:         {best_accuracy['overall_fpr']:.4f}\n")
        f.write(f"  F1 Macro:    {best_accuracy.get('overall_f1_macro', 'N/A')}\n")
        f.write(f"  F1 Correct:  {best_accuracy.get('overall_f1_correct', 'N/A')}\n")
        f.write(f"  F1 Incorrect:{best_accuracy.get('overall_f1_incorrect', 'N/A')}\n\n")

        f.write("-" * 70 + "\n")
        f.write("BEST BY LOWEST FPR (False Positive Rate):\n")
        f.write(f"  Config: {best_fpr['config']}\n")
        f.write(f"  Accuracy:    {best_fpr['overall_accuracy']:.4f}\n")
        f.write(f"  FPR:         {best_fpr['overall_fpr']:.4f}\n")
        f.write(f"  F1 Macro:    {best_fpr.get('overall_f1_macro', 'N/A')}\n")
        f.write(f"  F1 Correct:  {best_fpr.get('overall_f1_correct', 'N/A')}\n")
        f.write(f"  F1 Incorrect:{best_fpr.get('overall_f1_incorrect', 'N/A')}\n\n")

        if best_f1_macro:
            f.write("-" * 70 + "\n")
            f.write("BEST BY F1 MACRO:\n")
            f.write(f"  Config: {best_f1_macro['config']}\n")
            f.write(f"  Accuracy:    {best_f1_macro['overall_accuracy']:.4f}\n")
            f.write(f"  FPR:         {best_f1_macro['overall_fpr']:.4f}\n")
            f.write(f"  F1 Macro:    {best_f1_macro.get('overall_f1_macro', 'N/A')}\n")
            f.write(f"  F1 Correct:  {best_f1_macro.get('overall_f1_correct', 'N/A')}\n")
            f.write(f"  F1 Incorrect:{best_f1_macro.get('overall_f1_incorrect', 'N/A')}\n\n")

        f.write("-" * 70 + "\n")
        f.write("ALL RESULTS RANKED BY ACCURACY:\n")
        f.write(f"{'Rank':<6} {'Config':<30} {'Accuracy':<10} {'FPR':<10} {'F1 Macro':<12}\n")
        f.write("-" * 70 + "\n")
        sorted_results = sorted(valid_results, key=lambda x: x.get("overall_accuracy", 0), reverse=True)
        for i, r in enumerate(sorted_results, 1):
            f1m = r.get("overall_f1_macro", float("nan"))
            f1m_str = f"{f1m:.4f}" if not np.isnan(f1m) else "N/A"
            f.write(f"{i:<6} {r['config']:<30} {r['overall_accuracy']:<10.4f} "
                    f"{r['overall_fpr']:<10.4f} {f1m_str:<12}\n")

        f.write("\n" + "-" * 70 + "\n")
        f.write("ALL RESULTS RANKED BY F1 MACRO:\n")
        f.write(f"{'Rank':<6} {'Config':<30} {'Accuracy':<10} {'FPR':<10} {'F1 Macro':<12}\n")
        f.write("-" * 70 + "\n")
        sorted_by_f1 = sorted(valid_f1, key=lambda x: x.get("overall_f1_macro", 0), reverse=True)
        for i, r in enumerate(sorted_by_f1, 1):
            f1m = r.get("overall_f1_macro", float("nan"))
            f1m_str = f"{f1m:.4f}" if not np.isnan(f1m) else "N/A"
            f.write(f"{i:<6} {r['config']:<30} {r['overall_accuracy']:<10.4f} "
                    f"{r['overall_fpr']:<10.4f} {f1m_str:<12}\n")

    elapsed = time.time() - start_time
    print(f"\n{'=' * 70}")
    print(f"ALL EXPERIMENTS COMPLETE")
    print(f"Total time: {elapsed/60:.1f} minutes")
    print(f"Results saved to: {RESULTS_BASE}")
    print(f"  - comparison_summary.csv")
    print(f"  - best_config_report.txt")
    print(f"  - Per-experiment folders with CSVs + metrics")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
