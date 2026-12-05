#!/usr/bin/env python3
"""Sensitivity analysis: do the rankings of the three memory strategies survive different network settings?

Runs walkforward.py's experiment for every combination of hidden-layer size and epochs, for each index,
then reports for each index how often each strategy ranks first, whether the ranking changes across
settings, and whether the gaps are even larger than coin-flip noise.

Usage:
  python sensitivity.py --data data --period year
  python sensitivity.py --data data --hidden-list 8,16,64 --epochs-list 50,100,200 --seeds 3
"""
import argparse, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import walkforward as w


def plot_grid(df, target, hs, es, out):
    fig, axs = plt.subplots(len(hs), len(es), figsize=(3.6 * len(es), 2.9 * len(hs)), dpi=150, sharey=True, squeeze=False)
    n = int(df["n"].iloc[0])
    band = 1.96 * np.sqrt(0.25 / n)
    lo = max(0, 0.5 - 3 * band)
    hi = min(1, 0.5 + 3 * band)
    for i, h in enumerate(hs):
        for j, e in enumerate(es):
            ax = axs[i][j]
            sub = df[(df.hidden == h) & (df.epochs == e)].set_index("strategy").reindex(w.STRATS)
            ax.axhspan(0.5 - band, 0.5 + band, color="#E4E2DA", zorder=0)
            for k, s in enumerate(w.STRATS):
                ax.bar(k, sub.loc[s, "accuracy"], color=w.COLORS[s], width=0.7)
                ax.text(k, sub.loc[s, "accuracy"] + 0.004, f"{sub.loc[s, 'accuracy']:.1%}", ha="center", fontsize=8)
            ax.set_ylim(lo, hi)
            ax.set_xticks([])
            ax.set_title(f"{h} nodes, {e} epochs", fontsize=10, loc="left")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=w.COLORS[s]) for s in w.STRATS] + [plt.Rectangle((0, 0), 1, 1, color="#E4E2DA")]
    fig.legend(handles, [w.NAMES[s] for s in w.STRATS] + ["Chance range (95%)"], loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"{target}: accuracy of each strategy across network settings", x=0.01, ha="left", fontweight="bold")
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--target", default="each")
    ap.add_argument("--inputs", choices=["own", "all"], default="own")
    ap.add_argument("--period", choices=w.PERIOD, default="year")
    ap.add_argument("--lookback", type=int, default=5)
    ap.add_argument("--min-train", type=int, default=100)
    ap.add_argument("--hidden-list", default="8,16,64")
    ap.add_argument("--epochs-list", default="50,100,200")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="results_sensitivity")
    args = ap.parse_args()
    hs = [int(x) for x in args.hidden_list.split(",")]
    es = [int(x) for x in args.epochs_list.split(",")]
    os.makedirs(args.out, exist_ok=True)

    series = w.load_prices(args.data)
    targets = list(series) if args.target.lower() == "each" else [args.target.upper()]
    rows = []
    for t in targets:
        px = series[t].to_frame(t) if args.inputs == "own" else pd.concat(series, axis=1, join="inner")
        px = px.sort_index().dropna()
        d, fcols = w.build_dataset(px, t, args.lookback, args.period)
        for h in hs:
            for e in es:
                ns = argparse.Namespace(seeds=args.seeds, hidden=h, epochs=e, min_train=args.min_train, batch=args.batch)
                res = w.run(d, fcols, ns, t)
                if res.empty:
                    print(f"{t}: not enough data for {args.period} periods; add history or lower --min-train")
                    break
                summ, _ = w.summarize(res)
                n = int(summ["n_test_days"].iloc[0])
                for s in w.STRATS:
                    rows.append(dict(target=t, hidden=h, epochs=e, strategy=s, accuracy=summ.loc[s, "accuracy"], n=n))
                print(f"{t}: hidden={h:<3} epochs={e:<3} done", flush=True)
            else:
                continue
            break
    if not rows:
        raise SystemExit("No results.")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "sensitivity.csv"), index=False)

    print("\n=== Do the rankings hold up? ===")
    for t in targets:
        sub = df[df.target == t]
        if sub.empty:
            continue
        n = int(sub["n"].iloc[0])
        band = 1.96 * np.sqrt(0.25 / n)
        settings = sub.groupby(["hidden", "epochs"])
        orders, wins, spreads = [], {s: 0 for s in w.STRATS}, []
        for _, g in settings:
            g = g.sort_values("accuracy", ascending=False)
            orders.append(tuple(g["strategy"]))
            wins[g["strategy"].iloc[0]] += 1
            spreads.append(g["accuracy"].max() - g["accuracy"].min())
        k = len(orders)
        same = len(set(orders)) == 1
        mean_acc = sub.groupby("strategy")["accuracy"].mean().reindex(w.STRATS)
        print(f"\n{t}  ({k} settings, {n} test days; chance range 50% +/- {band:.1%})")
        print("  mean accuracy: " + ", ".join(f"{w.NAMES[s]} {mean_acc[s]:.1%}" for s in w.STRATS))
        print("  ranked first in: " + ", ".join(f"{w.NAMES[s]} {wins[s]}/{k}" for s in w.STRATS))
        print(f"  same ranking in every setting: {'yes' if same else 'no'}")
        print(f"  largest gap between strategies in a setting: {max(spreads):.1%}"
              f" ({'above' if max(spreads) > 2 * band else 'within'} what chance alone could produce)")
        plot_grid(sub, t, hs, es, os.path.join(args.out, f"sensitivity_{t}.png"))
    print(f"\nSaved to {args.out}/ (sensitivity.csv, sensitivity_<index>.png)")


if __name__ == "__main__":
    main()
