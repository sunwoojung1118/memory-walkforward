#!/usr/bin/env python3
"""Walk-forward comparison of three "memory" strategies for next-day stock-index direction.

Inputs : DJIA / SPX / COMP daily CSVs (Date,Open,High,Low,Close), e.g. from a Nasdaq/MarketWatch download.
Task   : from the last few days of returns of all three indices, predict whether the target index
         (default SPX) goes up the next day.
Walk-forward: data is cut into periods (year by default). For each test period, models only see data
         whose *label date* lies in earlier periods, so nothing leaks from the future.

Strategies (same network, same training code, only the memory differs):
  keep   Keep and extend : one network carried across periods, fine-tuned on the newest period only
  all    Retrain on all  : fresh network each period, trained on every past period
  reset  Reset yearly    : fresh network each period, trained on the latest past period only

Baselines: always_up, prev_day (repeat yesterday's direction), train_majority.

Usage:
  python walkforward.py --data data --period year
  python walkforward.py --data data --period week --lookback 3 --min-train 5   # tiny-data smoke test
"""
import argparse, glob, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier

STRATS = ["keep", "all", "reset"]
NAMES = {"keep": "Keep and extend", "all": "Retrain on all", "reset": "Reset yearly",
         "always_up": "Always up", "prev_day": "Repeat yesterday", "train_majority": "Train majority"}
COLORS = {"keep": "#1D9E75", "all": "#534AB7", "reset": "#D85A30",
          "always_up": "#888780", "prev_day": "#B4B2A9", "train_majority": "#D3D1C7"}
PERIOD = {"year": "Y", "quarter": "Q", "month": "M", "week": "W"}


def infer_name(path):
    up = os.path.basename(path).upper()
    for k in ("DJIA", "SPX", "COMP", "NDX"):
        if k in up:
            return k
    return os.path.splitext(os.path.basename(path))[0]


def load_prices(folder):
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        df = pd.read_csv(f, thousands=",")
        df["Date"] = pd.to_datetime(df["Date"], format="mixed")
        out[infer_name(f)] = df.set_index("Date")["Close"].sort_index()
    if not out:
        raise SystemExit(f"No CSV files found in {folder}")
    return out


def build_dataset(px, target, lookback, period):
    ret = np.log(px).diff().mul(100).dropna()  # percent log returns
    feats = pd.concat({f"{c}_lag{l}": ret[c].shift(l) for c in ret for l in range(lookback)}, axis=1)
    nret = ret[target].shift(-1)
    d = feats.assign(nret=nret, ldate=pd.Series(ret.index, index=ret.index).shift(-1))
    d = d.dropna()
    d["y"] = (d["nret"] > 0).astype(int)
    d["period"] = pd.PeriodIndex(d["ldate"], freq=PERIOD[period])  # period of the LABEL date
    fcols = [c for c in d.columns if "_lag" in c]
    return d, fcols


def new_model(seed, hidden, batch=32):
    return MLPClassifier(hidden_layer_sizes=(hidden,), activation="tanh", solver="adam",
                         learning_rate_init=1e-3, alpha=1e-3, batch_size=batch, random_state=seed)


def train(model, X, y, epochs):
    for _ in range(epochs):
        model.partial_fit(X, y, classes=[0, 1])
    return model


def run(d, fcols, args, target):
    keys = sorted(d["period"].unique())
    target_prev = f"{target}_lag0"
    models = {s: None for s in range(args.seeds)}  # keep-strategy network per seed
    rows = []
    for i in range(1, len(keys)):
        past = d[d["period"] < keys[i]]
        test = d[d["period"] == keys[i]]
        if len(past) < args.min_train or test.empty:
            continue
        last = d[d["period"] == keys[i - 1]]
        print(f"  [{target}] test period {keys[i]} ({i}/{len(keys)-1})", flush=True)
        Xte, yte, rte = test[fcols].values, test["y"].values, test["nret"].values
        preds = {s: [] for s in STRATS}
        for seed in range(args.seeds):
            if models[seed] is None:  # first usable period: initial training on everything seen so far
                models[seed] = train(new_model(seed, args.hidden, args.batch), past[fcols].values, past["y"].values, args.epochs)
            elif len(last):
                models[seed] = train(models[seed], last[fcols].values, last["y"].values, args.epochs)
            preds["keep"].append(models[seed].predict(Xte))
            m_all = train(new_model(seed, args.hidden, args.batch), past[fcols].values, past["y"].values, args.epochs)
            preds["all"].append(m_all.predict(Xte))
            src = last if len(last) >= 2 else past
            m_rs = train(new_model(seed, args.hidden, args.batch), src[fcols].values, src["y"].values, args.epochs)
            preds["reset"].append(m_rs.predict(Xte))
        base = {"always_up": [np.ones_like(yte)],
                "prev_day": [(test[target_prev].values > 0).astype(int)],
                "train_majority": [np.full_like(yte, int(past["y"].mean() >= 0.5))]}
        for name, plist in {**preds, **base}.items():
            for seed, p in enumerate(plist):
                rows.append(dict(period=str(keys[i]), strategy=name, seed=seed, n=len(yte),
                                 correct=int((p == yte).sum()), strat_ret=float((rte * p).sum()),
                                 buyhold_ret=float(rte.sum())))
    return pd.DataFrame(rows)


def summarize(res):
    per_seed = res.groupby(["strategy", "seed"]).agg(n=("n", "sum"), correct=("correct", "sum"),
                                                     ret=("strat_ret", "sum")).reset_index()
    per_seed["acc"] = per_seed["correct"] / per_seed["n"]
    s = per_seed.groupby("strategy").agg(n_test_days=("n", "first"), accuracy=("acc", "mean"),
                                         acc_seed_std=("acc", "std"), long_flat_return_pct=("ret", "mean"))
    s = s.reindex([k for k in NAMES if k in s.index])
    bh = res.drop_duplicates("period")["buyhold_ret"].sum()
    return s, bh


def plot(res, summ, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5), dpi=150, gridspec_kw={"width_ratios": [1, 1.4]})
    n = int(summ["n_test_days"].iloc[0])
    band = 1.96 * np.sqrt(0.25 / n)
    a1.axhspan(0.5 - band, 0.5 + band, color="#E4E2DA", zorder=0)
    a1.text(len(summ) - 0.5, 0.5 + band, "within chance range", ha="right", va="bottom", fontsize=9, color="#666")
    for i, (k, r) in enumerate(summ.iterrows()):
        a1.bar(i, r["accuracy"], color=COLORS[k], width=0.7)
        a1.text(i, r["accuracy"] + 0.005, f"{r['accuracy']:.1%}", ha="center", fontsize=10)
    a1.set_xticks(range(len(summ)))
    a1.set_xticklabels([NAMES[k] for k in summ.index], rotation=20, ha="right", fontsize=9)
    a1.set_ylim(max(0, 0.5 - 3 * band), min(1, 0.5 + 3 * band))
    a1.set_title(f"Pooled accuracy ({n} test days)", loc="left", fontweight="bold")
    pp = res[res.strategy.isin(STRATS)].groupby(["period", "strategy"]).apply(
        lambda g: g.correct.sum() / g.n.sum(), include_groups=False).unstack()
    for k in STRATS:
        a2.plot(pp.index, pp[k], marker="o", color=COLORS[k], label=NAMES[k], lw=2)
    a2.axhline(0.5, color="#888780", lw=0.8, ls="--")
    a2.set_ylim(0, 1)
    a2.set_title("Accuracy by test period", loc="left", fontweight="bold")
    a2.legend(frameon=False)
    for a in (a1, a2):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    plt.tight_layout()
    fig.savefig(out, facecolor="white")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="folder with the DJIA/SPX/NDX(/COMP) csv files")
    ap.add_argument("--target", default="each", help="index to predict (DJIA, SPX, NDX, COMP) or 'each' to run every index separately")
    ap.add_argument("--inputs", choices=["own", "all"], default="own",
                    help="own = use only the target index's own past returns; all = use every index's past returns")
    ap.add_argument("--period", choices=PERIOD, default="year")
    ap.add_argument("--lookback", type=int, default=5, help="number of past days of returns fed to the network (1 = only yesterday)")
    ap.add_argument("--min-train", type=int, default=100, help="minimum training rows before the first test period")
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=5, help="repeat with different random seeds and average")
    ap.add_argument("--batch", type=int, default=32, help="mini-batch size; larger (e.g. 128) is much faster but changes results slightly")
    ap.add_argument("--jobs", type=int, default=1, help="run indices in parallel on this many CPU cores")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    series = load_prices(args.data)
    targets = list(series) if args.target.lower() == "each" else [args.target.upper()]
    for t in targets:
        if t not in series:
            raise SystemExit(f"{t} not found. Available: {', '.join(series)}")

    def do_target(t):
        px = series[t].to_frame(t) if args.inputs == "own" else pd.concat(series, axis=1, join="inner")
        px = px.sort_index().dropna()
        out = os.path.join(args.out, t) if len(targets) > 1 else args.out
        os.makedirs(out, exist_ok=True)
        lines = [f"\n=== {t} (inputs: {args.inputs}) ===",
                 f"Loaded {len(px)} trading days: {px.index.min().date()} to {px.index.max().date()} ({', '.join(px.columns)})"]
        d, fcols = build_dataset(px, t, args.lookback, args.period)
        lines.append(f"{len(d)} labeled rows in {d['period'].nunique()} {args.period}(s)")
        res = run(d, fcols, args, t)
        if res.empty:
            lines.append("Not enough data for even one test period. Add more history or lower --min-train / use a shorter --period.")
            return "\n".join(lines), None
        summ, bh = summarize(res)
        res.to_csv(os.path.join(out, "per_period.csv"), index=False)
        summ.to_csv(os.path.join(out, "summary.csv"))
        plot(res, summ, os.path.join(out, "accuracy.png"))
        n = int(summ["n_test_days"].iloc[0])
        lines += [f"Test days: {n}. Coin-flip accuracy is 50% +/- {1.96*np.sqrt(0.25/n):.1%} (95%).",
                  f"Buy-and-hold return over the same days: {bh:.2f}%\n", summ.round(4).to_string(), f"Saved to {out}/"]
        s2 = summ.reset_index()
        s2.insert(0, "target", t)
        return "\n".join(lines), s2

    if args.jobs > 1 and len(targets) > 1:
        from joblib import Parallel, delayed
        outs = Parallel(n_jobs=min(args.jobs, len(targets)))(delayed(do_target)(t) for t in targets)
    else:
        outs = [do_target(t) for t in targets]
    summaries = []
    for text, s2 in outs:
        print(text)
        if s2 is not None:
            summaries.append(s2)
    if len(summaries) > 1:
        allsum = pd.concat(summaries)
        allsum.to_csv(os.path.join(args.out, "summary_all.csv"), index=False)
        piv = allsum.pivot(index="strategy", columns="target", values="accuracy").reindex([k for k in NAMES if k in set(allsum.strategy)])
        print("\n=== Accuracy by index ===")
        print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
