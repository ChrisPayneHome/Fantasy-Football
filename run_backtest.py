import pandas as pd

from fpl.backtest import walk_forward
from fpl.data import build_history
from fpl.features import SEASON, TARGET, build_features
from fpl.models import RidgeModel, RollingMeanBaseline, TwoStageModel

MIN_TRAIN_GW = 8  # testing starts at this gameweek of the latest season

history_raw = pd.read_parquet("data/player_history_data.parquet")  # or .parquet
current_raw = pd.read_parquet("data/current_player_data.parquet")

history = build_history(history_raw, current_raw)
df = build_features(history).dropna(subset=[TARGET]).reset_index(drop=True)

latest = df[df[SEASON] == df[SEASON].max()]
candidates = latest.loc[latest["GW"] >= MIN_TRAIN_GW, "t"]
if candidates.empty:
    raise SystemExit(
        f"Latest season has no gameweek {MIN_TRAIN_GW} or later. "
        "Lower MIN_TRAIN_GW or add earlier seasons.")
first_t = int(candidates.min())
print(f"Testing from t={first_t} (season {df[SEASON].max()}, GW {MIN_TRAIN_GW}).")

models = {
    "baseline": RollingMeanBaseline,
    "ridge": RidgeModel,
    "two_stage": TwoStageModel,
}

summary, by_gw = {}, {}
for name, factory in models.items():
    preds = walk_forward(df, factory, first_t)
    err = preds[TARGET] - preds["pred"]

    summary[name] = {
        "MAE": err.abs().mean(),
        "RMSE": (err ** 2).mean() ** 0.5,
        "corr": preds[TARGET].corr(preds["pred"]),
        "rows": len(preds),
    }
    by_gw[name] = preds.assign(abs_err=err.abs()).groupby("GW")["abs_err"].mean()
    print(f"{name}: done")

print("\nOverall, on test gameweeks:")
print(pd.DataFrame(summary).T.round(3))

print("\nMAE by gameweek:")
print(pd.DataFrame(by_gw).round(2))