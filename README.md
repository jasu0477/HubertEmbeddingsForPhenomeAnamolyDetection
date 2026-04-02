# HuBERT Phonological Deviation Detection System

This system provides an automated way to assess phonological deviation in speech audio. It uses state-of-the-art self-supervised learning (**HuBERT**) to generate severity scores for pronunciation accuracy.

## 🚀 Key Features

*   **Noise Reduction**: Advanced spectral gating and bandpass filtering to clean noisy recordings.
*   **Deviation Scoring**: Assigns a 0-100 severity score based on acoustic semantic distance.
*   **Smart Labeling**: Does not blindly trust file labels. It builds a "Golden Reference" from the majority of data and identifies outliers.
*   **Dynamic Thresholding**: Automatically predicts "Correct" vs "Incorrect" labels based on a calibrated threshold.

---

## 🛠️ Architecture

```mermaid
graph TD
    A[Raw Audio Input] -->|clean_audio.py| B(Noise Reduction)
    B --> C{HuBERT Model}
    C -->|Feature Extraction| D[Input Embedding]
    
    subgraph Reference Builder
    E[Correct Audio Samples] -->|Filter Outliers| F[Reference Pool]
    F --> C
    C --> G[Ref Embeddings]
    G -->|Mean| H[Reference Centroid]
    end
    
    D --> I(Cosine Similarity)
    H --> I
    I -->|1 - Similarity| J[Distance]
    J -->|Scaling| K[Final Score 0-100]
    
    style A fill:#ffcccc,stroke:#333
    style K fill:#ccffcc,stroke:#333
```

### 1. Noise Reduction (`clean_audio.py`)
Before analysis, audio is passed through a refinement pipeline:
1.  **Bandpass Filter (70Hz - 7500Hz)**: Removes low-frequency rumble (AC, wind) and high-frequency hiss.
2.  **Non-Stationary Spectral Gating**: Uses `noisereduce` to subtract background noise profiles that change over time.
3.  **Normalization**: Ensures consistent volume levels.

### 2. Feature Extraction (`hubert_scoring.py`)
We use the **HuBERT Base** model (`facebook/hubert-base-ls960`).

#### How HuBERT Works
HuBERT (Hidden Unit BERT) is a self-supervised speech model that learns by **predicting discrete targets** of masked audio.
1.  **Masking**: The model hides sections of the input audio stream.
2.  **Prediction**: It attempts to predict the pre-computed cluster assignment (hidden unit) for the masked sections.
3.  **Outcome**: By solving this prediction task, the model learns robust acoustic and linguistic representations, focusing on the *content* of speech rather than speaker identity or background noise.

*   **Why HuBERT?** Unlike MFCCs (which capture just sound), HuBERT captures *speech units* and *semantics*. It "understands" that an "Ah" sound is an "Ah" regardless of speaker voice.
*   **Embedding**: We extract the transformer's hidden states and pool them into a single vector (centroid) representing the entire word's pronunciation.

### 3. Scoring Logic

**Step A: Building the Reference**
1.  We collect all potential "correct" samples for a word (e.g., "BATH").
2.  **Outlier Removal**: We calculate an initial average. Any sample that is statistically far from this average (e.g., bottom 10%) is discarded. This prevents mislabeled "incorrect" files from corrupting the reference.
3.  **Final Centroid**: We calculate the mean vector of the remaining "pure" samples.

**Step B: Calculating Severity**
For a new test file:
1.  Extract its HuBERT embedding.
2.  Calculate **Cosine Similarity** ($S$) with the Reference Centroid.
3.  Convert to **Distance** ($D = 1 - S$).
4.  Scale to **Score** (0-100):
    $$ Score = \min \left( 100, \frac{D}{0.3} \times 100 \right) $$
    *(Scaling factor 0.3 is empirically derived. Distance > 0.3 usually means a different word or severe error.)*

---

## 💻 Usage

### Prerequisites
```bash
pip install torch transformers librosa numpy scipy soundfile noisereduce scikit-learn
```

### 1. Clean Audio
```bash
python clean_audio.py --input "dataset/raw" --output "dataset/clean"
```

### 2. Score Pronunciation
```bash
python hubert_scoring.py --word "BATH" --dir "dataset/clean/BATH" --output "results.csv" --threshold 40
```

### 3. Output Format (`csv`)
| Column | Description |
| :--- | :--- |
| `filename` | Name of the audio file. |
| `original_label` | Label derived from filename (e.g., if it contains "incorrect"). |
| `predicted_label` | **Smart Prediction**. "incorrect" if Score > Threshold, else "correct". |
| `score` | Severity (0 = Perfect, 100 = Severe Error). |
| `distance` | Raw Cosine Distance (0.0 - 2.0). |

---

## 📊 Interpreting Scores

*   **0 - 40**: **Excellent / Native-like**. Very close to the reference cluster.
*   **40 - 60**: **Acceptable**. Minor variations (accent, slight blur), but clearly intelligible.
*   **60 - 80**: **Noticeable Deviation**. Phoneme errors or strong substitutions.
*   **80 - 100**: **Severe**. Unintelligible or completely wrong word.

## ⚠️ Notes
*   **Reference Size**: The system needs at least ~3-5 correct samples to build a reliable reference.
*   **Environment**: The `KMP_DUPLICATE_LIB_OK` flag is set automatically to resolve OpenMP conflicts common in deep learning stacks.

# HubertEmbeddingsForPhenomeAnamolyDetection
