# Twitter Sentiment Analysis (Pro Version)

A state-of-the-art Sentiment Analysis engine built with **DistilBERT** (Deep Learning) and **Flask**. Trained on the Sentiment140 dataset (1.6 Million tweets).

## Features
- **Deep Learning Core**: Uses `DistilBertForSequenceClassification` for superior accuracy.
- **Explainable AI**: Highlights influential words to explain *why* a tweet is positive or negative.
- **Real-time Inference**: Fast API response times.
- **Modern UI**: Clean interface built with Tailwind CSS.

## Installation

1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Training

To train the model on the full dataset (Warning: Takes hours on CPU):

```bash
python3 train_bert.py --epochs 1
```

For a quick test run (to verify setup):
```bash
python3 train_bert.py --limit 100 --epochs 1
```

## Usage

1.  Start the Flask application:
    ```bash
    python3 app.py
    ```
2.  Open your browser to `http://localhost:5000`.

## Dataset
This project uses the [Sentiment140 dataset](https://www.kaggle.com/datasets/kazanova/sentiment140). Place `training.1600000.processed.noemoticon.csv` in the root directory before training.
