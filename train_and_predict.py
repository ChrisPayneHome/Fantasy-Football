import pandas as pd

from fpl.data import build_history, build_upcoming
from fpl.features import TARGET, build_features, predict_next_gameweek
from fpl.models import TwoStageModel

history_raw = pd.read_parquet("data/player_history_data.parquet")
current_raw = pd.read_parquet("data/current_player_data.parquet")

history = build_history(history_raw, current_raw)
train = build_features(history).dropna(subset=[TARGET]).reset_index(drop=True)
print(f"training rows: {len(train)}")
if train.empty:
    raise SystemExit("Training set is empty. See the [build_history] messages above.")
model = TwoStageModel().fit(train)

upcoming = build_upcoming(history_raw, current_raw)
preds = predict_next_gameweek(model, history, upcoming)
preds.to_csv("data/next_gw_predictions.csv", index=False)

bench = pd.DataFrame({
    "player": current_raw["id_x"].astype("int64"),
    "ep_next_num": pd.to_numeric(current_raw["ep_next"], errors="coerce"),
})
check = preds.merge(bench, on="player")
print("Correlation with FPL ep_next:", round(check["xp"].corr(check["ep_next_num"]), 3))
print(preds.sort_values("xp", ascending=False).head(10))