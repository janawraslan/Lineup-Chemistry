import numpy as np
import pandas as pd
import streamlit as st

st.title("Lineup Chemistry")
st.write("What changes when certain Warriors play together? (2025-26 regular season)")

ev = pd.read_csv("events.csv")
lineups = ev["players"].str.split("|", regex=False)
everyone = lineups.explode().value_counts()

picked = st.multiselect("Pick 1 to 3 players", list(everyone[everyone >= 300].index), max_selections=3)
if not picked:
    st.info("Pick at least one player to start.")
    st.stop()

ev["on"] = lineups.apply(lambda l: all(p in l for p in picked)).astype(int)
ev["chance"] = 1

# name, what to count, out of what, which team has the ball, which direction is good
stats = [
    ("Fast break shots %", "fastbreak", "shot", 1, 0),
    ("Dunks %", "dunk", "shot", 1, 0),
    ("Shots at the rim %", "rim", "shot", 1, 0),
    ("Threes %", "three", "shot", 1, 0),
    ("Baskets that were assisted %", "assisted", "made", 1, 0),
    ("Turnovers %", "turnover", "chance", 1, -1),
    ("Points per 100 chances", "points", "chance", 1, 1),
    ("Opponent points per 100 chances", "points", "chance", 0, -1),
    ("Opponent shots made %", "made", "shot", 0, -1),
    ("Opponent shots at the rim %", "rim", "shot", 0, -1),
    ("Opponent turnovers %", "turnover", "chance", 0, 1),
    ("Opponent fast break shots %", "fastbreak", "shot", 0, -1),
]

games = ev["game"].unique()
draws = np.random.default_rng(0).integers(0, len(games), size=(2000, len(games)))

rows = []
for name, top, bottom, warriors, good in stats:
    part = ev[ev["warriors"] == warriors]
    g = part.groupby(["game", "on"])[list(dict.fromkeys([top, bottom]))].sum().unstack("on", fill_value=0)
    g = g.reindex(games, fill_value=0)
    if any((c, s) not in g for c in (top, bottom) for s in (0, 1)):
        continue
    if min(g[(bottom, 0)].sum(), g[(bottom, 1)].sum()) < 150:
        continue
    a = 100 * g[(top, 1)].sum() / g[(bottom, 1)].sum()
    b = 100 * g[(top, 0)].sum() / g[(bottom, 0)].sum()
    gaps = 100 * (g[(top, 1)].values[draws].sum(1) / g[(bottom, 1)].values[draws].sum(1)
                  - g[(top, 0)].values[draws].sum(1) / g[(bottom, 0)].values[draws].sum(1))
    low, high = np.nanpercentile(gaps, [2.5, 97.5])
    if not (low > 0 or high < 0):
        verdict = "Could be luck"
    elif good == 0:
        verdict = "Clearly more" if a > b else "Clearly less"
    else:
        verdict = "Clearly better" if (a - b) * good > 0 else "Clearly worse"
    rows.append({"Side": "Offense" if warriors else "Defense", "Stat": name,
                 "Together": round(a, 1), "Otherwise": round(b, 1), "Result": verdict})

if not rows:
    st.warning("Not enough evidence for this combination.")
    st.stop()

table = pd.DataFrame(rows)
clear = table[table["Result"] != "Could be luck"]
st.subheader("What clearly changes")
if clear.empty:
    st.write("Nothing stands out from normal luck for this group.")
for r in clear.itertuples():
    st.write(f"- **{r.Stat}**: {r.Together} together, {r.Otherwise} otherwise ({r.Result.lower()})")

for side in ["Offense", "Defense"]:
    st.subheader(side)
    st.table(table[table["Side"] == side].drop(columns="Side").set_index("Stat").style.format(precision=1))

st.caption("Together = all picked players on court. A chance is a shot or a turnover; free throws are not counted. "
           "This does not separate the effect of other players on court, and with many stats a few can look clear by luck.")
