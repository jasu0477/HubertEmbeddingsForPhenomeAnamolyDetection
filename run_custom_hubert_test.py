import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from hubert_scoring import PhonologyScorer
from run_hubert_experiments import run_single_experiment

def run_custom_test():
    scorer = PhonologyScorer()
    
    config = {
        "threshold": 72.0,
        "outlier_percentile": 80,
        "distance_scale": 0.3,
        "max_length_sec": 3,
        "use_professional_audio": True
    }
    
    run_name = "custom_test_prof_audio_thresh72_dist0.3_outlier80"
    run_dir = os.path.join(PROJECT_ROOT, "results", run_name)
    os.makedirs(run_dir, exist_ok=True)
    
    print(f"Running custom HuBERT test with config: {config}")
    print(f"Results will be saved to: {run_dir}")
    
    overall_metrics = run_single_experiment(scorer, config, run_dir)
    
    print("\nTest completed.")
    print(f"Overall Accuracy: {overall_metrics.get('accuracy', 'N/A'):.4f}")
    print(f"Overall FPR: {overall_metrics.get('fpr', 'N/A'):.4f}")
    print(f"Overall F1 Macro: {overall_metrics.get('f1_macro', 'N/A'):.4f}")
    
if __name__ == "__main__":
    run_custom_test()
