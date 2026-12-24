from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fpl.features import FEATURES, MINUTES, TARGET

PLAYED_MINUTES = 60


class RollingMeanBaseline:
    """Naive benchmark: predict the player's average of the last 6 gameweeks."""
    name = "rolling_mean_baseline"

    def fit(self, train):
        return self

    def predict(self, df):
        return df["total_points_roll6"].fillna(0).to_numpy()


class RidgeModel:
    name = "ridge"

    def fit(self, train):
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge())
        grid = GridSearchCV(
            pipe,
            {"ridge__alpha": [0.1, 1, 10, 100]},
            cv=TimeSeriesSplit(n_splits=4),
            scoring="neg_mean_absolute_error",
        )
        grid.fit(train[FEATURES], train[TARGET])
        self.model_ = grid.best_estimator_
        return self

    def predict(self, df):
        return self.model_.predict(df[FEATURES])


class TwoStageModel:
    """E[points] = P(plays 60+ mins) * E[points | plays]."""
    name = "two_stage_gbm"

    def fit(self, train):
        X = train[FEATURES]
        played = (train[MINUTES] >= PLAYED_MINUTES).astype(int)

        self.clf_ = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, l2_regularization=1.0, random_state=0,
        ).fit(X, played)

        mask = played == 1
        self.reg_ = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, l2_regularization=1.0, random_state=0,
        ).fit(X[mask], train.loc[mask, TARGET])
        return self

    def predict_play_prob(self, df):
        return self.clf_.predict_proba(df[FEATURES])[:, 1]

    def predict_points_if_played(self, df):
        return self.reg_.predict(df[FEATURES])

    def predict(self, df):
        return self.predict_play_prob(df) * self.predict_points_if_played(df)
