# IPL WINPREDICT 2027
**IPL Match Winner Prediction Using Statistical Analysis and Machine Learning** - a 3rd-year CSE (AIML) Data Science project.

Streamlit app that applies course topics (descriptive/inferential statistics, probability, linear algebra, calculus,
correlation/regression, machine learning) to real IPL ball-by-ball data (1,243 matches, 2008-2026).

## Quick start (Windows, Python 3.12)
```powershell
cd IPL-WINPREDICT-2027
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
The processed tables (`data/processed/`) and trained models (`models/saved/`) are already included, so the app starts immediately.
If you delete them, the app rebuilds them automatically from `data/raw/ipl_csv2.zip` (takes under a minute).

Rebuild manually:
```powershell
python -m src.preprocessing     # raw zip -> data/processed/*.csv
python -m src.model             # train + evaluate + save models/saved/ipl_winpredict_bundle.joblib
python -m tests.test_pipeline   # integrity, leakage, symmetry tests
```

## Dataset
Source: **Cricsheet** - https://cricsheet.org/downloads/ipl_csv2.zip (ball-by-ball CSV + per-match `_info.csv`).
Licence: Open Data Commons Attribution License v1.0 (keep attribution). The original zip is stored unmodified in `data/raw/ipl_csv2.zip`.
If it is missing and the download fails, download the URL above manually and save it as `data/raw/ipl_csv2.zip`.

### Cleaning decisions (`src/preprocessing.py`)
| Issue | Handling |
|---|---|
| Renamed franchises | Delhi Daredevils->Delhi Capitals, Kings XI Punjab->Punjab Kings, RCB Bangalore->Bengaluru, Rising Pune Supergiant(s) unified. Deccan Chargers, Gujarat Lions, Kochi, Pune Warriors stay separate franchises |
| Venue spellings | 44 spellings merged into 41 grounds (`src/config.py`) |
| Season labels (`2007/08`, `2020/21`) | Season = calendar year of the match date |
| Super Overs (innings 3+) | Kept in deliveries (`is_super_over=1`), excluded from totals and player stats |
| Tied matches | Winner = Super Over/eliminator winner (`result_type = tie_superover`) |
| No result (9 matches) | No winner; excluded from win statistics and ML |
| D/L matches | Flagged `dls=1`; excluded from scoring-distribution analyses |
| Wickets | `retired hurt` is not a wicket; bowler wickets exclude run-outs and retirements |

## Modules
1. **IPL Dashboard** - KPIs, scoring trends, win %, toss, bat-first vs chase, top batters/bowlers, venues; filters for season, team, venue, stage.
2. **Statistics Lab** - descriptive + inferential topics, each with definition, formula, Python source, live result, chart, interpretation.
3. **Probability Lab** - rules, conditional probability, Bayes, total probability, PMF/PDF/CDF, Binomial, Poisson, LLN, counting.
4. **Linear Algebra & Calculus** - vectors, matrices, determinant, eigen, PCA (standardised), SVD, cosine similarity; limits, derivatives, gradients, gradient descent, MLE optimisation.
5. **Correlation & Regression** - covariance, Pearson/Spearman, heatmap, simple + multiple OLS, residual diagnostics, and a genuinely pre-match regression of first-innings scores.
6. **ML Prediction** - pre-match winner model (Logistic Regression, Random Forest, Platt-calibrated RF; pre-toss / post-toss / post-toss + playing-XI strength) and a **live in-match win-probability model** for the chasing team.
7. **Players, Roles & 2027 Squads** - rule-based role classification, a next-season high-performer classifier, data-derived 2027 squads / playing XI with % increase/decrease. Optional upload of an official squad CSV (`team,player`).
9. **Classification** - dedicated teaching module: two binary classification tasks (chase outcome from match state; pre-match winner), data view, preprocessing, six classifiers (Logistic Regression, KNN, Naive Bayes, Decision Tree, Random Forest, Gradient Boosting), grouped cross-validation, chronological test, confusion matrix, ROC, threshold trade-off, overfitting curves, tree rules, permutation importance and a live classify form, with the explanation written on the page.
8. **Data Explorer** - browse, filter, download the real tables and ball-by-ball scorecards.

Modules 2-5 are **educational demonstrations** (tagged on each page). Only Module 6 makes predictions.

## ML design in brief
* Features are built by `FormState`, which only ever sees matches from earlier dates (Elo, win %, last-5 form, head-to-head, venue record, and post-toss: toss/role record).
* Pre-toss and post-toss models are separate. Train: seasons <= 2024; test: 2025-2026 (144 matches).
* Team-order symmetric: mirrored training data + intercept-free logistic regression.
* Leakage is *tested* (`tests/test_pipeline.py`): deleting all future matches, or flipping the target match's own result, does not change its features.

### Honest results (test seasons 2025-26, n = 144)
| Model | Accuracy | ROC-AUC | Brier | Log loss |
|---|---|---|---|---|
| Coin flip (reference) | 0.50 | 0.50 | 0.250 | 0.693 |
| Pre-toss Logistic Regression | 0.40 | 0.45 | 0.254 | 0.702 |
| Pre-toss Random Forest | 0.51 | 0.53 | 0.252 | 0.698 |
| Post-toss Logistic Regression | 0.51 | 0.52 | 0.253 | 0.699 |
| Post-toss RF + Platt calibration | 0.51 | 0.56 | 0.250 | 0.693 |

Adding playing-XI strength (prior batting/bowling ratings of the XI) did **not** help either (accuracy ~0.51, log loss 0.705).

**None of the pre-match models clearly beats a coin flip on the test seasons.** This is a legitimate finding - IPL outcomes are very noisy and
history-only features carry little information - and the app reports it as is. Do not describe this model as accurate.

### Why not 97% accuracy?
A pre-match model cannot honestly reach 97% in IPL: matches are close to coin flips and anything that scores that high would be leaking the result.
The **live model** shows where high accuracy is real: on 142 unseen 2025-26 chases (logistic regression on score, wickets, balls left, target) it is
about 65% accurate before the chase starts, ~75% at 10 overs, ~85% at 15 overs and ~90% at 19 overs (overall 79%, ROC-AUC 0.90).

### Next-season player classifier
Predicts whether a player's next-season impact/match (runs + 25 x wickets) is above the median. Test (2025-26): ~69% accuracy, ROC-AUC ~0.75,
but the simple "same as this season" baseline scores ~70%, so form persistence is the main signal.

### 2027 squads
The dataset ends in 2026, so **official 2027 squads are not included and nothing about them is invented**. The page shows each team's 2026 players ranked by performance,
a projected balanced XI, and % change vs 2025. Upload an official squad CSV to replace the player list.

## Folder structure
```
app.py  requirements.txt  README.md  PROJECT_STATUS.md
data/raw/ipl_csv2.zip   data/processed/*.csv
pages/1..6_*.py          src/*.py          models/saved/   tests/   .streamlit/config.toml
```
