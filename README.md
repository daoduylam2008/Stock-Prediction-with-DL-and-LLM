# Stock Prediction with Deep Learning and RAG
 
Two complementary approaches to stock analysis:
 
1. **Price forecasting (PyTorch)** - an LSTM and a feed-forward ANN predict next-day Close from a 30-day window of price/volume features; a linear **stacking meta-model** blends them.
2. **RAG analysis (`rag.py` + `RAG/`)** - retrieves news, prices and fundamentals for a ticker, scores news sentiment, and emits a structured buy / hold / sell recommendation as JSON.
 
> **Disclaimer:** research / educational code. Not financial advice.
 
## Pipeline
 
```
yfinance OHLCV -> features -> chronological split (70/15/15) -> scale (fit on train only)
   -> 30-day windows -> LSTM + ANN (early-stopped on val)
   -> meta-model (fit on val predictions) -> test metrics in USD + plots
```
 
Features: Close, Volume, daily Return, MA7, MA21, 7-day Volatility, 5-day Momentum.
Target: next-day Close.
 
### Leakage safeguards
- Scalers are fit on the **training rows only**.
- Warm-up rows from rolling indicators are dropped (no global-median imputation).
- Base models are early-stopped on **validation**, never on test.
- The meta-model is trained on base-model predictions for **validation** data (out-of-sample for the base models).
- A **naive baseline** ("tomorrow = today") is reported; a model that cannot beat it has learned nothing useful. Directional accuracy is reported too.
 
## Project structure
 
| File | Purpose |
|---|---|
| `main.py` | End-to-end training + evaluation entry point |
| `data_loader.py` | Download, features, leak-free scaling, windowing, loaders |
| `models.py` | `StockDataset` |
| `trainers.py` | `LSTM`, `ANN`, `MetaModel` |
| `training.py` | Hyper-parameters, seeding, per-epoch train / eval |
| `base.py` | Train LSTM / ANN, batch inference |
| `meta.py` | Train the stacking meta-model |
| `evaluation.py` | Metrics (R2, MAE, MSE, RMSE, directional accuracy), naive baseline |
| `plot.py` | Loss curves, predictions, metric comparison |
| `rag.py`, `RAG/` | News / fundamentals retrieval, sentiment, recommendation JSON |
| `test.ipynb` | Experiments |
 
## Setup
 
```bash
git clone https://github.com/daoduylam2008/Stock-Prediction-with-DL-and-LLM.git
cd Stock-Prediction-with-DL-and-LLM
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
 
## Usage
 
**Train and evaluate**
```bash
python main.py                                   # AAPL, 2015-2024
python main.py --ticker MSFT --start 2016-01-01 --end 2024-01-01 --window 30
```
Plots are written to `outputs/` (`training_curves.png`, `predictions.png`, `metrics_comparison.png`).
 
**RAG analysis**
```bash
python rag.py AAPL
```
Prints JSON with `fundamental_indicators`, `news_corpus_analysis`, `daily_aggregated_sentiment`, `predictive_signals` and `investment_recommendation`.
 
## Configuration
 
Edit `training.py` (epochs, learning rates, seed) and `data_loader.py` (ticker, dates, window, split fractions).
 
## Limitations
 
- Predicting the **price level** of a trending series gives high R2 almost by construction; judge models against the naive baseline and directional accuracy, not R2 alone.
- Single ticker, single chronological split; no transaction costs or walk-forward backtest.
- Sentiment in `rag.py` is lexicon-based (TextBlob) and the decision rule is heuristic.
 
