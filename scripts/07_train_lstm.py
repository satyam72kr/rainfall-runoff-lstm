"""
Step 4: LSTM train karna, aur train/val/test par evaluate karna.

Design choices (references):
    Architecture, 365-din input  : Kratzert et al. (2018), HESS 22, 6005-6022
    Optimizer Adam, lr 1e-3      : Kingma and Ba (2015), ICLR
    Early stopping on validation : Prechelt (1998), Neural Networks: Tricks of the Trade
    Loss MSE (normalized Q)      : NSE bhi squared error par based hai

Har epoch ke baad train loss, val loss aur val NSE log hota hai (learning curves ke liye).
Best val NSE wala model save hota hai. Test set sirf end mein, ek baar.

Negative predicted flow physically namumkin hai, isliye final predictions 0 par clip
hote hain (metrics clipped predictions par).

Usage:
    python scripts/07_train_lstm.py --dataset data_processed/15008_dataset.csv
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rrlstm.data import TARGET, SequenceDataset, compute_stats, denormalize, eval_mask  # noqa: E402
from rrlstm.metrics import all_metrics, nse  # noqa: E402
from rrlstm.model import LSTMRunoff  # noqa: E402


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, ds, batch_size=1024):
    model.eval()
    preds = []
    for x, _ in DataLoader(ds, batch_size=batch_size, shuffle=False):
        preds.append(model(x).numpy())
    return np.concatenate(preds) if preds else np.array([])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--seq-len", type=int, default=365)
    p.add_argument("--hidden", type=int, default=20)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    stem = args.dataset.stem.replace("_dataset", "")
    run = args.run_name or f"{stem}_lstm_seed{args.seed}"
    res_dir, model_dir = args.out_dir / "results", args.out_dir / "models"
    res_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.dataset, index_col="date", parse_dates=True)
    stats = compute_stats(df)
    q_stat = stats[TARGET]

    ds = {s: SequenceDataset(df, s, args.seq_len, stats) for s in ["train", "val", "test"]}
    for s, d in ds.items():
        print(f"{s:5s}: {len(d)} samples ({d.dates.min().date()} to {d.dates.max().date()})")

    train_loader = DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(ds["val"], batch_size=1024, shuffle=False)
    val_obs = df.loc[ds["val"].dates, TARGET].to_numpy()

    model = LSTMRunoff(n_inputs=2, hidden=args.hidden, layers=args.layers,
                       dropout=args.dropout)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {n_params}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    log, best_nse, best_epoch, wait = [], -np.inf, 0, 0
    best_path = model_dir / f"{run}.pt"
    print(f"\n{'epoch':>5} {'train_loss':>11} {'val_loss':>9} {'val_NSE':>8} {'sec':>5}")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_losses = []
        for x, y in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            tr_losses.append(loss.item() * len(y))
        train_loss = sum(tr_losses) / len(ds["train"])

        model.eval()
        with torch.no_grad():
            va = [(loss_fn(model(x), y).item() * len(y)) for x, y in val_loader]
        val_loss = sum(va) / len(ds["val"])
        val_pred = np.clip(denormalize(predict(model, ds["val"]), q_stat), 0, None)
        val_nse = nse(val_obs, val_pred)

        log.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                    "val_nse": val_nse})
        mark = ""
        if val_nse > best_nse:
            best_nse, best_epoch, wait = val_nse, epoch, 0
            torch.save(model.state_dict(), best_path)
            mark = " *best"
        else:
            wait += 1
        print(f"{epoch:5d} {train_loss:11.4f} {val_loss:9.4f} {val_nse:8.3f} "
              f"{time.time() - t0:5.1f}{mark}")
        if wait >= args.patience:
            print(f"Early stopping: {args.patience} epochs se val NSE nahi sudhra")
            break

    pd.DataFrame(log).to_csv(res_dir / f"{run}_learning_curve.csv", index=False)
    print(f"\nBest epoch {best_epoch}, val NSE {best_nse:.3f}. Model: {best_path}")

    # ---- Final evaluation (best model) ----
    model.load_state_dict(torch.load(best_path))
    out = df[[TARGET, "split"]].rename(columns={TARGET: "q_obs"})
    out["q_lstm"] = np.nan
    for s in ["train", "val", "test"]:
        d_all = SequenceDataset(df, s, args.seq_len, stats, require_target=False)
        out.loc[d_all.dates, "q_lstm"] = np.clip(denormalize(predict(model, d_all), q_stat), 0, None)
    out["q_persistence"] = out["q_obs"].shift(1)
    out["eval_mask"] = eval_mask(df)

    results = {}
    for s in ["train", "val", "test"]:
        d = out[(out["split"] == s) & out["eval_mask"]]
        results[s] = {"LSTM": all_metrics(d["q_obs"], d["q_lstm"]),
                      "Persistence": all_metrics(d["q_obs"], d["q_persistence"])}

    rows = []
    for s, r in results.items():
        for m, v in r.items():
            rows.append({"split": s, "model": m, **v})
    table = pd.DataFrame(rows).set_index(["split", "model"])
    print("\nResults (same days for both models: Q(t) and Q(t-1) observed):")
    print(table[["n_days", "NSE", "KGE", "KGE_r", "KGE_alpha", "KGE_beta", "RMSE"]]
          .round(3).to_string())

    out.to_csv(res_dir / f"{run}_predictions.csv")
    with open(res_dir / f"{run}_metrics.json", "w") as f:
        json.dump({"config": {k: str(v) for k, v in vars(args).items()},
                   "best_epoch": best_epoch, "n_params": n_params,
                   "norm_stats": stats, "results": results}, f, indent=2)
    print(f"\nSaved: {res_dir}/{run}_*.csv/json")


if __name__ == "__main__":
    main()
