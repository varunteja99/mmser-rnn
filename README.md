# Multimodal Speech Emotion Recognition using Recurrent Neural Networks

A deep learning approach to recognize human emotions from speech using both audio signals and text transcriptions. This project implements Bidirectional LSTM and Bidirectional GRU classifiers that achieve **88.3% accuracy** on the IEMOCAP dataset.

## Overview

Speech Emotion Recognition (SER) is a challenging task due to the ambiguous nature of human emotions. This project addresses this challenge by leveraging **multimodal learning** - combining audio features with text transcriptions to improve emotion classification accuracy.

### Key Features

- **Multimodal Approach**: Combines audio signal processing with NLP techniques
- **Deep Learning Models**: Implements both Bi-LSTM and Bi-GRU classifiers
- **BERT Integration**: Uses fine-tuned BERT for extracting contextual text embeddings
- **Comprehensive Audio Feature Extraction**: MFCCs, pitch, harmonics, speech energy, and more
- **High Accuracy**: Achieves 88.3% accuracy, outperforming several baseline methods

## Architecture

```
┌─────────────────┐     ┌──────────────────────┐
│   Audio (.wav)  │────→│  Audio Feature       │────┐
│                 │     │  Extraction (Librosa)│    │
└─────────────────┘     └──────────────────────┘    │
                                                    ├──→ Concatenate ──→ Bi-LSTM/Bi-GRU ──→ Emotion
┌─────────────────┐     ┌──────────────────────┐    │
│  Transcription  │────→│  BERT + TF-IDF       │────┘
│     (Text)      │     │  Feature Extraction  │
└─────────────────┘     └──────────────────────┘
```

## Dataset

**IEMOCAP (Interactive Emotional Dyadic Motion Capture)** - A multimodal database collected at USC containing:
- ~12 hours of audio-visual data
- 10 speakers across 5 recorded sessions
- 6 emotion classes: Angry, Happy, Sad, Fear, Surprise, Neutral
- Audio files with corresponding text transcriptions

## Features Extracted

### Audio Features
| Feature | Description |
|---------|-------------|
| MFCCs (13) | Mel-Frequency Cepstral Coefficients |
| Signal Mean | Mean amplitude of the signal |
| Signal Std | Standard deviation of amplitude |
| RMSE | Root Mean Square Energy (mean & std) |
| Silence | Proportion of quiet segments |
| Harmonics | Harmonic content using median filtering |
| Autocorrelation | Pitch-related features |

### Text Features
- **TF-IDF**: Term Frequency-Inverse Document Frequency vectors
- **BERT Embeddings**: 768-dimensional contextual embeddings from fine-tuned BERT-base

## Model Architecture

### Bi-LSTM Classifier
- 5 Bidirectional LSTM layers
- Hidden dimension: 256
- Dropout: 0.2
- Output: 6 emotion classes

### Bi-GRU Classifier
- 5 Bidirectional GRU layers
- Hidden dimension: 256
- Dropout: 0.2
- Output: 6 emotion classes

## Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Bi-GRU** | **88.32%** | **88.33%** | **88.89%** | **88.57%** |
| Bi-LSTM | 87.91% | 88.29% | 87.99% | 88.02% |

### Confusion Matrix (Bi-GRU)

The model performs particularly well on:
- **Sad**: Highest true positive rate
- **Fear & Surprise**: Near-perfect classification
- **Happy & Neutral**: Strong performance

## Project Structure

```
mmser-rnn/
├── Multimodal Speech Emotion Recognition/
│   ├── Audio_Features Extraction.ipynb    # Audio feature extraction pipeline
│   ├── Audio_Features Visualizations.ipynb # Visualization of audio features
│   ├── Data Preprocessing*.ipynb          # Data preprocessing notebooks
│   ├── MFCC Extraction.ipynb              # MFCC feature extraction
│   ├── text-features-extraction-using-bert.ipynb  # BERT fine-tuning & features
│   ├── combine_csv.ipynb                  # Feature concatenation
│   │
│   ├── lstm-final-model/                  # Final Bi-LSTM model
│   │   ├── lstm_a_t.ipynb                 # Training notebook
│   │   ├── config.py                      # Hyperparameters
│   │   ├── utils.ipynb                    # Utility functions
│   │   └── bi_lstm-best_model_*.pth       # Trained model weights
│   │
│   ├── gru-final-model/                   # Final Bi-GRU model
│   │   ├── gru-a-t.ipynb                  # Training notebook
│   │   ├── config.py                      # Hyperparameters
│   │   └── bi_gru-best_model_*.pth        # Trained model weights
│   │
│   ├── LSTM/                              # LSTM experiments
│   │   ├── A+T/                           # Audio + Text multimodal
│   │   ├── Audio/                         # Audio-only baseline
│   │   └── Text/                          # Text-only baseline
│   │
│   └── GRU(A+T)/                          # GRU experiments
│
├── B170064CS_Major_Project_PART_2_Report.pdf  # Detailed project report
└── README.md
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended for training)

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/mmser-rnn.git
cd mmser-rnn

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Data Preprocessing
```bash
# Run the data preprocessing notebooks in order:
# 1. Data Preprocessing(Labels+Vectors).ipynb
# 2. Data Preprocessing part 2.ipynb
```

### 2. Feature Extraction
```bash
# Extract audio features
# Run: Audio_Features Extraction.ipynb

# Extract text features using BERT
# Run: text-features-extraction-using-bert.ipynb

# Combine features
# Run: combine_csv.ipynb
```

### 3. Training
```bash
# For Bi-LSTM model
# Run: lstm-final-model/lstm_a_t.ipynb

# For Bi-GRU model
# Run: gru-final-model/gru-a-t.ipynb
```

## Technologies Used

- **Deep Learning**: PyTorch
- **NLP**: Transformers (Hugging Face), BERT
- **Audio Processing**: Librosa
- **Data Processing**: Pandas, NumPy, Scikit-learn
- **Visualization**: Matplotlib, Seaborn

## Comparison with Related Work

| Method | Dataset | Accuracy |
|--------|---------|----------|
| **Ours (Bi-GRU)** | **IEMOCAP** | **88.3%** |
| **Ours (Bi-LSTM)** | **IEMOCAP** | **87.9%** |
| Hierarchical Fusion [6] | IEMOCAP | 76.1% |
| MDRE [2] | IEMOCAP | 68.8-71.8% |
| LSTM [7] | IEMOCAP | 64.2% |

## Future Improvements

- Incorporate video modality for trimodal emotion recognition
- Implement Tensor Fusion Networks for better feature combination
- Add Zero Crossing Rate and Spectral Roll-Off audio features
- Explore attention mechanisms for feature fusion

## References

1. Huang et al., "Speech Emotion Recognition Using CNN," ACM MM 2014
2. Yoon et al., "Multimodal Speech Emotion Recognition Using Audio and Text," arXiv 2018
3. McFee et al., "librosa: Audio and Music Signal Analysis in Python," 2015
4. Zadeh et al., "Tensor Fusion Network for Multimodal Sentiment Analysis," arXiv 2017
5. Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers," arXiv 2019
6. Majumder et al., "Multimodal Sentiment Analysis using Hierarchical Fusion," arXiv 2018
7. Sahu, "Multimodal Speech Emotion Recognition and Ambiguity Resolution," arXiv 2019

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Author

**Chundru Varun Teja**
B.Tech in Computer Science and Engineering
National Institute of Technology Sikkim (2021)

---

*This project was completed as a Major Project for the B.Tech degree under the supervision of Dr. Pratyay Kuila.*
