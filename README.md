# Hull Tactical Market Prediction

Minimal starter for the [Kaggle competition](https://www.kaggle.com/competitions/hull-tactical-market-prediction).  
Pipeline highlights:
- Polars feature factory (momentum/RSI/MACD/Bollinger/vol/lag/ratios) applied to both train/test.
- Denoising autoencoder on RankGauss data provides latent factors used by every downstream model.
- LightGBM + XGBoost + lightweight ResNet blend (0.45/0.35/0.20) → final signal mapped to the required range via `RetToSignalParameters`.
- Built-in replica of Kaggle’s inference server for local dry-runs, so the exact same script works on your machine and inside a Kaggle Notebook.

## Setup
1. Python ≥3.10, virtual env recommended.
2. Install deps (trim as needed):
   ```bash
   pip install polars numpy pandas scikit-learn lightgbm xgboost torch kaggle seaborn matplotlib
   ```
3. Download data:
   ```bash
   kaggle competitions download -c hull-tactical-market-prediction -p data
   unzip data/hull-tactical-market-prediction.zip -d data
   ```
   Ensure `data/train.csv` and `data/test.csv` exist.

## Usage
Run the end-to-end script (loads data, builds features, trains models, prints local metric, starts inference gateway if `test.csv` is present):
```bash
python hull_starter_notebook.py
```
Tweak `SIGNAL_MULTIPLIER`, model hyperparameters, or blend weights directly inside the script.

Optional visual checks:
```bash
python utils/visualize_data.py
```
Plots land in `plots/`.

## Repo Map
- `hull_starter_notebook.py` &mdash; main training + inference pipeline.
- `data/` &mdash; Kaggle CSVs (ignored by git).
- `kaggle_evaluation/` &mdash; local copy of Kaggle’s inference utilities.
- `utils/visualize_data.py` &mdash; quick EDA helper.
- `plots/` &mdash; visualization outputs.
- `submission.parquet` &mdash; reference submission artifact.

## Notes
- The inference server streams predictions row-by-row just like Kaggle; watch the console output for the final metric when running locally.
- CUDA is used automatically when available; on CPU reduce estimators/hidden dims if needed.

Happy modeling!

