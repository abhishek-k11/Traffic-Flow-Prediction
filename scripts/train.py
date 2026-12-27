"""Train one neural model: python scripts/train.py --model stgraphnet

Add --track to record the run in MLflow.
"""

import argparse
import json
from pathlib import Path

import torch

from trafficflow.data import load_pems08
from trafficflow.models import MODEL_NAMES
from trafficflow.training import fit

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default="stgraphnet")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--track", action="store_true", help="record the run in MLflow")
    args = parser.parse_args()
    if args.track:
        import mlflow  # noqa: F401  (fail now, not after an hour of training)

    run = f"{args.model}_seed{args.seed}"
    model, history = fit(
        args.model,
        load_pems08(args.data_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        checkpoint=args.out_dir / "checkpoints" / f"{run}.pt",
        device=args.device,
        log=lambda message: print(message, flush=True),
    )
    log_path = args.out_dir / "results" / "logs" / f"{run}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(history, indent=1))
    print(
        f"{sum(p.numel() for p in model.parameters()):,} parameters, "
        f"best val MAE {min(h['val_mae'] for h in history):.2f}"
    )
    if args.track:
        from trafficflow.tracking import log_run

        settings = ("model", "epochs", "batch_size", "lr", "seed", "device")
        log_run(
            "California training",
            run,
            {name: getattr(args, name) for name in settings},
            {"best_val_mae": min(h["val_mae"] for h in history)},
            {k: {h["epoch"]: h[k] for h in history} for k in ("train_mae", "val_mae")},
            [args.out_dir / "checkpoints" / f"{run}.pt", log_path],
        )
        print("recorded in MLflow")
