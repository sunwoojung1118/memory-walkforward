# Does Memory Matter? Walk-forward stock-index prediction

Code for a first-year seminar paper (UNIV 197, DePauw University) that asks whether the way a
neural network *remembers* the past changes how well it predicts the next day's market direction.

A small neural network predicts whether the DJIA, S&P 500 and Nasdaq-100 will rise or fall the next
day. The network is identical in every condition; only its memory differs:

| Strategy | What happens at the start of each new test year |
|---|---|
| **Keep and extend** (`keep`) | one network per seed is carried across years and fine-tuned on the previous year only |
| **Retrain on all** (`all`) | a new network is trained from scratch on every year before the test year |
| **Reset yearly** (`reset`) | a new network is trained from scratch on the previous year only |

Baselines: `always_up`, `prev_day` (repeat yesterday), `train_majority`.

For each test year from 2001 to 2026 the models only see data from earlier years (walk-forward), then
predict every trading day of the test year with frozen weights.

## Files

- `walkforward_colab.ipynb`: the Colab notebook used for the reported runs (download data, run, view results).
- `walkforward.py`: the main experiment (network, three strategies, baselines, accuracy and plots).
- `sensitivity.py`: optional sensitivity analysis (hidden size x epochs). Slow; off by default.
- `requirements.txt`: Python packages.

## Run it

**Google Colab (easiest).** Upload `walkforward_colab.ipynb` to Colab and choose Runtime > Run all.

**Locally.** The notebook's first cell downloads the data with `yfinance`; the same steps by hand:

```bash
pip install -r requirements.txt
python -c "
import yfinance as yf, os
os.makedirs('data', exist_ok=True)
for name, tk in {'DJIA':'^DJI','SPX':'^GSPC','NDX':'^NDX'}.items():
    df = yf.download(tk, start='2000-01-01', auto_adjust=False, progress=False)
    df.columns = df.columns.get_level_values(0)
    df[['Open','High','Low','Close']].to_csv(f'data/{name}.csv')
"
python walkforward.py --data data --period year --batch 128 --jobs 3 --seeds 3 --out results
```

Settings of the reported runs: 5-day input of the index's own daily percentage log returns, one hidden
layer of 16 tanh units, Adam (learning rate 1e-3, L2 penalty 1e-3), 100 epochs per training call,
batch size 128, three random seeds, test years 2001-2026 (6,517 test days per index).

## Reported results (next-day direction accuracy, %)

| | DJIA | SPX | NDX |
|---|---|---|---|
| Keep and extend | 50.5 | 51.3 | 51.7 |
| Retrain on all | 52.1 | 52.2 | 53.2 |
| Reset yearly | 51.1 | 51.4 | 52.0 |
| Always up | 53.3 | 53.9 | 54.7 |
| Train majority | 52.9 | 53.2 | 54.6 |
| Repeat yesterday | 48.3 | 47.7 | 49.2 |

## Notes

- Data come from Yahoo Finance (unadjusted close). The reported run used data from 2000-01-03 to
  2026-12-01. Downloading later adds newer days and Yahoo may revise old values, so the numbers can
  differ slightly from the table above. Library versions can also change results a little.
- This project compares ways of remembering. It is not a trading system, and no strategy beat the
  trivial "always up" rule.
