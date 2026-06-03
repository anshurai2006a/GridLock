# Flipkart Gridlock Demand Prediction

This project builds a regression pipeline for the Flipkart Gridlock traffic demand problem.

## What it does

- Loads `train.csv` and `test.csv`
- Engineers geohash, temporal, and categorical features
- Trains a stacked ensemble of LightGBM and HistGradientBoostingRegressor
- Produces `submission.csv` matching the sample format

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Run

Put `train.csv`, `test.csv`, and `sample_submission.csv` in the project root, then run:

```bash
python train_submit.py
```

The script will create `submission.csv` and display cross-validation metrics.
