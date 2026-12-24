import pulp

SQUAD_SIZE = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
XI_MIN = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}
XI_MAX = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}


def pick_squad(players, budget=100.0, max_per_team=3):
    """
    players: DataFrame with columns name, team, position, price (£m), xp (expected points).
    Returns the selected 15 with boolean `starter` and `captain` columns.
    """
    p = players.reset_index(drop=True)
    n = len(p)
    xp = p["xp"].tolist()
    price = p["price"].tolist()
    pos = p["position"].tolist()
    team = p["team"].tolist()

    prob = pulp.LpProblem("fpl_squad", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("in_squad", range(n), cat="Binary")
    s = pulp.LpVariable.dicts("starter", range(n), cat="Binary")
    c = pulp.LpVariable.dicts("captain", range(n), cat="Binary")

    # The captain's points count twice, so they're added again.
    prob += pulp.lpSum(xp[i] * (s[i] + c[i]) for i in range(n))

    prob += pulp.lpSum(price[i] * x[i] for i in range(n)) <= budget
    prob += pulp.lpSum(x.values()) == 15
    prob += pulp.lpSum(s.values()) == 11
    prob += pulp.lpSum(c.values()) == 1
    for i in range(n):
        prob += s[i] <= x[i]
        prob += c[i] <= s[i]

    for P in SQUAD_SIZE:
        idx = [i for i in range(n) if pos[i] == P]
        prob += pulp.lpSum(x[i] for i in idx) == SQUAD_SIZE[P]
        prob += pulp.lpSum(s[i] for i in idx) >= XI_MIN[P]
        prob += pulp.lpSum(s[i] for i in idx) <= XI_MAX[P]

    for T in set(team):
        prob += pulp.lpSum(x[i] for i in range(n) if team[i] == T) <= max_per_team

    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[prob.status] != "Optimal":
        raise RuntimeError("No feasible squad. Check that there are enough eligible players.")

    out = p.assign(
        in_squad=[x[i].value() > 0.5 for i in range(n)],
        starter=[s[i].value() > 0.5 for i in range(n)],
        captain=[c[i].value() > 0.5 for i in range(n)],
    )
    return out[out["in_squad"]].sort_values(["starter", "xp"], ascending=False)
