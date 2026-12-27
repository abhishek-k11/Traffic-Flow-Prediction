"""Score baselines and trained models on the PEMS08 test split.

Writes results/pems08.json. Uses every checkpoint found in checkpoints/.
"""

import argparse
import json
from pathlib import Path

from trafficflow.baselines import historical_average, last_value, linear_regression, targets
from trafficflow.data import WindowLoader, load_pems08, split_origins
from trafficflow.metrics import evaluate
from trafficflow.models import MODEL_NAMES, load_checkpoint
from trafficflow.training import predict

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out", type=Path, default=Path("results/pems08.json"))
    args = parser.parse_args()

    data = load_pems08(args.data_dir)
    origins = split_origins(len(data.flow))
    test = origins["test"]
    true = targets(data, test)
    train_end = int(len(data.flow) * 0.6)

    results = {
        "historical_average": evaluate(historical_average(data, train_end, test), true),
        "last_value": evaluate(last_value(data, test), true),
        "linear_regression": evaluate(linear_regression(data, origins["train"], test), true),
    }
    for name in MODEL_NAMES:
        path = args.checkpoints / f"{name}_seed0.pt"
        if path.exists():
            results[name] = evaluate(
                predict(load_checkpoint(path), WindowLoader(data, test, 256)), true
            )

    print(f"{'model':20s} {'MAE':>7s} {'RMSE':>7s} {'MAPE':>7s} {'15min':>7s} {'60min':>7s}")
    for name, r in results.items():
        a, steps = r["average"], r["by_step"]
        print(
            f"{name:20s} {a['mae']:7.2f} {a['rmse']:7.2f} {a['mape']:6.1f}% "
            f"{steps[2]['mae']:7.2f} {steps[11]['mae']:7.2f}"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
