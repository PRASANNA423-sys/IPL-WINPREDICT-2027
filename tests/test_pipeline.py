"""Basic validation. Run from the project root:  python -m tests.test_pipeline"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from src import model as M
from src.data_loader import load


def test_data_integrity():
    m, inn = load("matches"), load("innings")
    assert m.match_id.is_unique and len(m) == 1243
    assert not set(m.team1) & {"Delhi Daredevils", "Kings XI Punjab", "Royal Challengers Bangalore"}
    assert m.result_type.isin(["runs", "wickets", "tie_superover", "no_result"]).all()
    assert (m[m.result_type == "no_result"].winner.isna()).all()
    assert set(inn.innings) == {1, 2}
    assert (inn.wickets <= 10).all() and (inn.legal_balls <= 126).all()


def test_no_future_leakage():
    m = load("matches")
    full, _ = M.build_feature_table(m)
    rng = np.random.default_rng(0)
    for k in rng.choice(len(full), 6, replace=False):
        row = full.iloc[k]
        # (1) delete every match AFTER this date: features must be unchanged
        cut, _ = M.build_feature_table(m[m.date <= row.date])
        r2 = cut[cut.match_id == row.match_id].iloc[0]
        for f in M.POST_FEATURES:
            assert abs(row[f] - r2[f]) < 1e-12, (f, row.match_id)
        # (2) flip this match's own result: its own features must be unchanged
        m2 = m.copy()
        i = m2.index[m2.match_id == row.match_id][0]
        m2.loc[i, "winner"] = m2.loc[i, "team1"] if m2.loc[i, "winner"] != m2.loc[i, "team1"] else m2.loc[i, "team2"]
        alt, _ = M.build_feature_table(m2)
        r3 = alt[alt.match_id == row.match_id].iloc[0]
        for f in M.POST_FEATURES:
            assert abs(row[f] - r3[f]) < 1e-12, ("own result leaked", f)


def test_symmetry():
    b = M.get_bundle()
    for v, args in (("pre", ()), ("post", ("Mumbai Indians", "bat"))):
        p1 = M.predict_match(b, "Mumbai Indians", "Chennai Super Kings", "Wankhede Stadium (Mumbai)", *args)["p_team1"]
        p2 = M.predict_match(b, "Chennai Super Kings", "Mumbai Indians", "Wankhede Stadium (Mumbai)", *args)["p_team1"]
        assert abs(p1 + p2 - 1) < 1e-9


def test_chronological_split():
    b = M.get_bundle()
    tp = b["test_preds"]["pre"]
    assert tp.season.min() > M.TRAIN_END_SEASON


def test_xi_no_future_leakage():
    from src.players import build_player_match, build_xi_table
    pm = build_player_match()
    full, _ = build_xi_table(pm)
    d = pm.date.sort_values().iloc[len(pm) // 2]
    cut, _ = build_xi_table(pm[pm.date <= d])
    a = full.merge(cut, on=["match_id", "team"], suffixes=("", "_c"))
    assert len(a) > 0 and np.allclose(a.xi_bat, a.xi_bat_c) and np.allclose(a.xi_bowl, a.xi_bowl_c)


def test_live_model_sane():
    from src import live as lv
    b = lv.get_live()
    safe = lv.predict_live(b, 160, 120, 2, 96)      # 40 needed off 24 balls, 8 wkts in hand
    risky = lv.predict_live(b, 160, 120, 8, 96)     # same, 2 wkts in hand
    assert safe > risky and 0 <= risky <= 1
    assert lv.predict_live(b, 120, 118, 1, 114) > 0.9   # 2 needed off 6 balls


def test_classification_module():
    from src import classification as C
    o = C.run_all("Pre-match winner (before the toss)")
    assert len(o["models"]) == 6 and o["task"]["X_train"].shape[0] > 1000
    assert o["task"]["test_df"].season.min() > C.TRAIN_END            # chronological split
    assert all(0 <= r["roc_auc"] <= 1 for r in o["results"].values())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
