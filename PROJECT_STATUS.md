# PROJECT STATUS - IPL WinPredict 2027
Generated on 22 Nov 2026 from the supplied `ipl_csv2.zip` (Cricsheet, data through 2026-05-31).

## Verification performed
* All 7 Streamlit scripts run headlessly (`streamlit.testing.AppTest`) with **zero exceptions**; the real server boots and `/_stcore/health` returns `ok`.
* The Predict button was exercised for both pre-toss and post-toss paths.
* `python -m tests.test_pipeline`: data integrity, **future-leakage test**, team-order symmetry, chronological split - all PASS.
* NOT done: visual inspection in a real browser (no browser available here), and testing on Windows itself. Please open every page once and report layout problems.

## Update (round 2)
Added: playing-XI features (`src/players.py`), live in-match win-probability model (`src/live.py`), page 7 (player roles, next-season classifier, 2027 projected squads/XI with % change),
page 8 (Data Explorer). The leakage tests caught and fixed a small leak in the player-rating prior (it used the whole-dataset average); `tests/` now has 6 passing tests.
Pre-match accuracy is still ~50% (honest); the live model reaches ~65% -> ~90% as the chase progresses. Official 2027 squads are NOT in the data (see page 7 upload option).

## Update (round 3)
Added `pages/9_Classification.py` + `src/classification.py` (requested by teacher). Chase-outcome task: test accuracy ~77-79% (baseline 55.6%), ROC-AUC ~0.88-0.90.
Pre-match task: ~50% for every model (honest; CV ~50%). First load of the page trains/cross-validates 6 models (~20 s), then it is cached.

## Completed
- [x] Data loader reading directly from the raw zip; preprocessing into 5 processed tables (matches, innings, batting, bowling, deliveries).
- [x] Module 1 Dashboard (all listed metrics; filters: season, team, venue, stage).
- [x] Module 2 Statistics Lab - all descriptive topics, plus sampling methods, sampling distributions/SE, CLT, CIs/MoE, hypothesis tests (one-sample, Welch, paired, binomial, chi-square), Type I/II, power, sampling bias. Matplotlib Q-Q plot included.
- [x] Module 3 Probability Lab - all listed topics.
- [x] Module 4 Linear Algebra & Calculus - all listed topics (PCA uses standardised features; manual eigen-decomposition cross-checked against scikit-learn and SVD).
- [x] Module 5 Correlation & Regression - covariance, Pearson, Spearman, heatmap, simple/multiple OLS, residual plots, pre-match chronological regression.
- [x] Module 6 ML - LR, RF, calibrated RF, baselines; accuracy/precision/recall/F1/ROC-AUC/Brier/log loss, confusion matrix, ROC, reliability diagram, coefficients, permutation importance; Joblib bundle; interactive predictor with explanation and historical stats; retrain button.
- [x] Dark theme per your palette, Inter font (Google Fonts), consistent chart styling.

## Partially completed / needs your judgement
- Model performance is at chance level (see README table). Improving it is the main open task (see next steps). Do not present it as predictive skill.
- Some interpretation sentences are static text written after checking the default view; if you change filters, the dynamic numbers update but a few explanatory sentences are general. Re-read them against what you see.
- The "Statistics Lab" slider widgets re-run simulations (1000-3000 draws); on a slow machine a rerun may take a few seconds.

## Not implemented
- Player-level features in the ML model (squads/playing XI), home-venue flags, weather/pitch data.
- Live match (in-play) win-probability model.
- Deployment config; unit tests beyond `tests/test_pipeline.py`; browser/UI screenshots.

## Known limitations
- Only 144 test matches -> metrics have wide uncertainty (accuracy 95% CI is about +/-8 points).
- Franchise changes between seasons (auctions, new teams) make history less informative.
- `Google Fonts` need internet; offline the app falls back to the system sans-serif.
- Requires scikit-learn >= 1.6 (`FrozenEstimator`) and Streamlit >= 1.50 (`width="stretch"`).
- A tied match with a Super Over counts as a win for the Super Over winner.

## How to run
See README.md (Windows PowerShell commands). Python 3.12.

## Next steps (in Antigravity)
1. `pip install -r requirements.txt`, `streamlit run app.py`, click through every page; note any layout or wording issues.
2. Improve the ML (in `src/model.py`): add rolling team batting/bowling strength from `innings.csv`/`deliveries_clean.csv.gz` (computed only from earlier matches), squad-based features using each match's player list (extend `read_raw_info`), home-ground flag, days of rest, and tune on more validation seasons. Re-check with `python -m tests.test_pipeline` after every change - the leakage test must still pass.
3. Report the test metrics honestly in your project report, including that results are near chance and why.
4. Add screenshots to `assets/` and a methodology chapter for the report (the "Method & leakage controls" tab has the text).
5. Deploy later (Streamlit Community Cloud): commit `data/processed/` and `models/saved/`, keep `requirements.txt`.
