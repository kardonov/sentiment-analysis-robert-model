# 🔮 SentiCore — RoBERTa Sentiment Analysis App

Aplikasi Streamlit untuk Sentiment Analysis menggunakan RoBERTa Transformer.

## 📦 Instalasi

```bash
pip install -r requirements.txt
```

## 🚀 Menjalankan Aplikasi

```bash
streamlit run app.py
```

## 🌟 Fitur

| Halaman | Deskripsi |
|---------|-----------|
| 📊 Dataset Explorer | Preview data, distribusi sentimen, statistik teks |
| 🧹 Data Preprocessing | 8-step pipeline: lowercase → tokenize → lemmatize |
| ☁️ Word Clouds | Word cloud per sentimen + top-words bar chart |
| 🤖 RoBERTa Model | Arsitektur, training simulation, classification report |
| 🔍 Live Prediction | Prediksi single text & batch prediction |

## 🗂 Dataset

- **Sumber:** [Financial PhraseBank — Kaggle](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news)
- **Kelas:** Positive · Neutral · Negative
- **Ukuran:** ~5,000 sampel kalimat berita keuangan

## 🤖 Model

**RoBERTa** (Robustly Optimized BERT Approach) dari Hugging Face:
- `roberta-base` fine-tuned untuk 3-class classification
- Optimizer: AdamW (lr = 2e-5)
- Epochs: 3 | Batch size: 16 | Max length: 128

## 🎨 Tema

Dark Purple dengan aksen gradient menggunakan font **Syne** + **DM Mono**.
