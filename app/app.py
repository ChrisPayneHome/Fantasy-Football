import pandas as pd
import streamlit as st

from ..fpl.optimise import pick_squad

st.set_page_config(page_title="FPL Squad Planner", layout="wide")
st.title("FPL next gameweek predictions")


@st.cache_data
def load_predictions(path):
    return pd.read_csv(path)


preds = load_predictions("../data/next_gw_predictions.csv")

with st.sidebar:
    budget = st.number_input("Budget (£m)", min_value=80.0, max_value=120.0,
                             value=100.0, step=0.5)
    min_play = st.slider("Minimum chance of playing", 0.0, 1.0, 0.6, 0.05)

eligible = preds[preds["p_play"].fillna(1) >= min_play]

st.subheader("Player predictions")
st.dataframe(preds.sort_values("xp", ascending=False))

if st.button("Pick best squad"):
    try:
        squad = pick_squad(eligible, budget=budget)
    except RuntimeError as e:
        st.error(str(e))
    else:
        captain = squad.loc[squad["captain"], "name"].iloc[0]
        st.subheader("Selected squad")
        st.metric("Captain", captain)
        st.metric("Expected points (starting XI, captain doubled)",
                  round(squad.loc[squad["starter"], "xp"].sum()
                        + squad.loc[squad["captain"], "xp"].sum(), 1))
        st.dataframe(squad[["name", "team", "position", "price", "p_play", "xp",
                            "starter", "captain"]])