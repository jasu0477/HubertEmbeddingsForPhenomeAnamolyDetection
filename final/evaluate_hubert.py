
# import os
# import glob
# import pandas as pd
# from sklearn.metrics import f1_score, accuracy_score, classification_report

# def evaluate_metrics():
#     path = r"c:\Users\aryan\college\FinalYear\final"
#     all_files = glob.glob(os.path.join(path, "*_scores.csv"))
    
#     results = []
    
#     all_y_true = []
#     all_y_pred = []
    

#     with open("analysis_report.txt", "w", encoding="utf-8") as f:
#         header = f"{'Word':<20} {'Accuracy':<10} {'F1 (Macro)':<10} {'F1 (Correct)':<12} {'F1 (Incorrect)':<12}\n"
#         separator = "-" * 70 + "\n"
        
#         print(header, end="")
#         f.write(header)
#         print(separator, end="")
#         f.write(separator)
        
#         for filename in sorted(all_files):
#             try:
#                 df = pd.read_csv(filename)
#                 df = df.dropna(subset=['original_label', 'predicted_label'])
                
#                 y_true = df['original_label'].str.strip().str.lower()
#                 y_pred = df['predicted_label'].str.strip().str.lower()
                
#                 if len(y_true) == 0:
#                     continue
                    
#                 acc = accuracy_score(y_true, y_pred)
#                 f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
                
#                 labels = sorted(list(set(y_true) | set(y_pred)))
#                 report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
                
#                 f1_correct = report.get('correct', {}).get('f1-score', 0.0)
#                 f1_incorrect = report.get('incorrect', {}).get('f1-score', 0.0)
                
#                 word_name = os.path.basename(filename).replace('_scores.csv', '')
                
#                 line = f"{word_name:<20} {acc:.4f}     {f1_macro:.4f}     {f1_correct:.4f}       {f1_incorrect:.4f}\n"
#                 print(line, end="")
#                 f.write(line)
                
#                 results.append({
#                     'Word': word_name,
#                     'Accuracy': acc,
#                     'F1 Score (Macro)': f1_macro,
#                     'F1 Score (Correct)': f1_correct,
#                     'F1 Score (Incorrect)': f1_incorrect
#                 })
                
#                 all_y_true.extend(y_true)
#                 all_y_pred.extend(y_pred)
                
#             except Exception as e:
#                 print(f"Error processing {filename}: {e}")

#         print(separator, end="")
#         f.write(separator)
        
#         if all_y_true:
#             overall_acc = accuracy_score(all_y_true, all_y_pred)
#             overall_f1_macro = f1_score(all_y_true, all_y_pred, average='macro', zero_division=0)
#             overall_report = classification_report(all_y_true, all_y_pred, output_dict=True, zero_division=0)
#             overall_f1_correct = overall_report.get('correct', {}).get('f1-score', 0.0)
#             overall_f1_incorrect = overall_report.get('incorrect', {}).get('f1-score', 0.0)
            
#             line = f"{'OVERALL':<20} {overall_acc:.4f}     {overall_f1_macro:.4f}     {overall_f1_correct:.4f}       {overall_f1_incorrect:.4f}\n"
#             print(line, end="")
#             f.write(line)
    
# if __name__ == "__main__":
#     evaluate_metrics()
import os
import glob
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, classification_report


def evaluate_metrics():
    path = r"c:\Users\aryan\college\FinalYear\final"
    all_files = glob.glob(os.path.join(path, "*_scores.csv"))

    all_y_true = []
    all_y_pred = []

    with open("analysis_report_hubert.txt", "w", encoding="utf-8") as f:
        header = (
            f"{'Word':<20} "
            f"{'Accuracy':<10} "
            f"{'FPR':<10} "
            f"{'F1 (Macro)':<12} "
            f"{'F1 (Correct)':<14} "
            f"{'F1 (Incorrect)':<14}\n"
        )
        separator = "-" * 90 + "\n"

        print(header, end="")
        f.write(header)
        print(separator, end="")
        f.write(separator)

        for filename in sorted(all_files):
            try:
                df = pd.read_csv(filename)
                df = df.dropna(subset=["original_label", "predicted_label"])

                y_true = df["original_label"].str.strip().str.lower()
                y_pred = df["predicted_label"].str.strip().str.lower()

                if len(y_true) == 0:
                    continue

                acc = accuracy_score(y_true, y_pred)

                # ---------- False Positive Rate ----------
                fp = ((y_true == "correct") & (y_pred == "incorrect")).sum()
                tn = ((y_true == "correct") & (y_pred == "correct")).sum()
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

                unique_true_labels = set(y_true)

                report = classification_report(
                    y_true, y_pred, output_dict=True, zero_division=0
                )

                f1_correct = report.get("correct", {}).get("f1-score", np.nan)

                # ---------- Handle Incorrect Class Properly ----------
                if "incorrect" in unique_true_labels:
                    f1_incorrect = report.get("incorrect", {}).get("f1-score", np.nan)
                else:
                    f1_incorrect = np.nan

                # ---------- Macro F1 only if both classes exist ----------
                if unique_true_labels == {"correct", "incorrect"}:
                    f1_macro = f1_score(y_true, y_pred, average="macro")
                else:
                    f1_macro = np.nan

                word_name = os.path.basename(filename).replace("_scores.csv", "")

                line = (
                    f"{word_name:<20} "
                    f"{acc:<10.4f} "
                    f"{fpr:<10.4f} "
                    f"{(f1_macro if not np.isnan(f1_macro) else 'N/A')!s:<12} "
                    f"{f1_correct:<14.4f} "
                    f"{(f1_incorrect if not np.isnan(f1_incorrect) else 'N/A')!s:<14}\n"
                )

                print(line, end="")
                f.write(line)

                all_y_true.extend(y_true)
                all_y_pred.extend(y_pred)

            except Exception as e:
                print(f"Error processing {filename}: {e}")

        print(separator, end="")
        f.write(separator)

        # ---------- Overall Metrics ----------
        if all_y_true:
            overall_acc = accuracy_score(all_y_true, all_y_pred)

            overall_report = classification_report(
                all_y_true, all_y_pred, output_dict=True, zero_division=0
            )

            overall_f1_correct = overall_report.get("correct", {}).get(
                "f1-score", np.nan
            )
            overall_f1_incorrect = overall_report.get("incorrect", {}).get(
                "f1-score", np.nan
            )

            unique_overall = set(all_y_true)
            if unique_overall == {"correct", "incorrect"}:
                overall_f1_macro = f1_score(all_y_true, all_y_pred, average="macro")
            else:
                overall_f1_macro = np.nan

            fp = ((pd.Series(all_y_true) == "correct") &
                  (pd.Series(all_y_pred) == "incorrect")).sum()
            tn = ((pd.Series(all_y_true) == "correct") &
                  (pd.Series(all_y_pred) == "correct")).sum()
            overall_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

            line = (
                f"{'OVERALL':<20} "
                f"{overall_acc:<10.4f} "
                f"{overall_fpr:<10.4f} "
                f"{(overall_f1_macro if not np.isnan(overall_f1_macro) else 'N/A')!s:<12} "
                f"{overall_f1_correct:<14.4f} "
                f"{(overall_f1_incorrect if not np.isnan(overall_f1_incorrect) else 'N/A')!s:<14}\n"
            )

            print(line, end="")
            f.write(line)


if __name__ == "__main__":
    evaluate_metrics()
