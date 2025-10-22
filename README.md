# 🎙️ Speech Emotion Recognition using Wav2Vec, Temporal Transformer, Attention Pooling, and Prototypical Loss

This repository presents a **Speech Emotion Recognition (SER)** system designed to classify human emotions from speech using a deep learning pipeline built on **Wav2Vec**, **Temporal Transformer**, **Attention Pooling**, and **Prototypical Loss**.  
The model is implemented in **PyTorch** and trained on the **IEMOCAP dataset**.

---

## 📚 Overview

The proposed system extracts robust speech representations using **HuBERT (Wav2Vec2)** and leverages the **temporal structure** of speech through transformer encoders.  
By applying **attention pooling** and **prototypical loss**, the model learns emotion-aware embeddings that cluster similar emotions effectively.

---

## 🧩 Proposed Pipeline

![image](<img width="576" height="302" alt="image" src="https://github.com/user-attachments/assets/3aa74f5a-87a7-4381-9862-f34548ad820d" />
)

1. **Speech Audio Files (.wav)** — input audio files from IEMOCAP.
2. **Audio Preprocessing** — audio resampled to 16 kHz using Librosa.
3. **Feature Extraction** — embeddings extracted with Wav2Vec2/HuBERT processor.
4. **Stratified Train-Validation Split** — ensures balanced emotion class distribution.
5. **Temporal Transformer** — 4 encoder layers capture temporal dependencies in speech.
6. **Attention Pooling** — weighted aggregation over time steps.
7. **Prototypical Loss** — clusters embeddings of similar emotions.
8. **Training Process** — Adam optimizer (lr = 1e-5), early stopping, evaluation metrics.

---

## ⚙️ Implementation Details

- **Framework:** PyTorch  
- **Pretrained model:** HuBERT / Wav2Vec2  
- **Feature extractor:** `Wav2Vec2FeatureExtractor`  
- **Optimizer:** Adam (`lr=1e-5`)  
- **Loss:** Prototypical + Cross Entropy  
- **Hardware:** Google Colab Pro (GPU-enabled)  
- **Reproducibility:** Fixed random seeds across NumPy, PyTorch, and CUDA

---

## 🎯 Results

| Emotion | Precision | Recall | F1-score | Support |
|----------|------------|--------|-----------|----------|
| Neutral  | 0.78 | 0.76 | 0.77 | 342 |
| Happy    | 0.81 | 0.75 | 0.78 | 327 |
| Sad      | 0.83 | 0.83 | 0.83 | 221 |
| Angry    | 0.77 | 0.90 | 0.83 | 217 |
| **Accuracy** |  |  | **0.80** | 1107 |
| **Macro Avg** | 0.80 | 0.81 | 0.80 | 1107 |
| **Weighted Avg** | 0.80 | 0.80 | 0.80 | 1107 |

---

## 🔬 Ablation Study

To evaluate the contribution of each architectural component, several variants were compared:

| Model Variant | Accuracy | Precision | Recall | F1-score |
|----------------|-----------|------------|----------|-----------|
| No Attention Pooling (Transformer + Mean Pooling) | 0.78 | 0.78 | 0.78 | 0.77 |
| No Transformer (Projection + Attention Pooling) | 0.41 | 0.42 | 0.44 | 0.39 |
| Cross-Entropy Loss (no Prototypical Loss) | 0.66 | 0.67 | 0.66 | 0.66 |
| **Full Model (Transformer + Attention Pooling + Prototypical Loss)** | **0.80** | **0.80** | **0.81** | **0.80** |

**Observation:**  
Each component contributes significantly to model performance. The **Full Model** achieves the best overall metrics, demonstrating the synergistic effect of combining transformer-based temporal modeling, attention pooling, and prototypical loss.

---

## 📈 Key Takeaways

- Wav2Vec-based embeddings are highly effective for capturing speech emotion cues.  
- Temporal Transformers successfully model temporal dependencies across utterances.  
- Attention Pooling enhances focus on emotion-relevant time steps.  
- Prototypical Loss improves class separation in embedding space.

---

## 🚀 How to Run

```bash
# 1. Clone this repository
git clone https://github.com/jvl-13/Speech-Emotion-Recognition.git
cd Speech-Emotion-Recognition

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run training
python train.py

# 4. Evaluate model
python evaluate.py
