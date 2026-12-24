import numpy as np
import pandas as pd

from fpl.features import TARGET


def walk_forward(df, make_model, first_t, step=5):
    """Retrain every `step` gameweeks, predicting only on the block that follows."""
    out = []
    for start in range(first_t, int(df["t"].max()) + 1, step):
        train = df[df["t"] < start]
        test = df[(df["t"] >= start) & (df["t"] < start + step)]
        if test.empty:
            continue
        model = make_model().fit(train)
        out.append(test.assign(pred=model.predict(test)))
    return pd.concat(out)


def score(preds):
    err = preds[TARGET] - preds["pred"]
    return {"MAE": err.abs().mean(), "RMSE": np.sqrt((err ** 2).mean())}
