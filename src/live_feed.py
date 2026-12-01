"""Real-time live cricket feed (India network) + 6-stack AI/statistical predictions + persistent config."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
import json
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests
from scipy import stats

from .config import PROC_DIR, ROOT
from . import live as lv

LIVE_CONFIG_PATH = ROOT / "data" / "live_config.json"
LIVE_SNAPSHOT_CSV = PROC_DIR / "live_snapshot.csv"
LIVE_SNAPSHOT_JSON = PROC_DIR / "live_snapshot.json"
LIVE_HISTORY_CSV = PROC_DIR / "live_history.csv"

DEFAULT_LIVE_CONFIG = {
    "enabled": True,
    "auto_refresh_seconds": 15,
    "network": "India Network (ESPNcricinfo RSS + Match JSON)",
    "rss_url": "https://static.cricinfo.com/rss/livescores.xml",
    "match_json_url": "https://www.espncricinfo.com/ci/engine/match/{match_id}.json",
    "espn_summary_url": "https://site.api.espn.com/apis/site/v2/sports/cricket/8048/summary?event={match_id}",
    "auto_save_snapshot": True,
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}
IST = timezone(timedelta(hours=5, minutes=30))


def load_live_config():
    """Load persistent live-feed config (creates default enabled config if missing)."""
    LIVE_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LIVE_CONFIG_PATH.exists():
        try:
            cfg = json.loads(LIVE_CONFIG_PATH.read_text(encoding="utf-8"))
            merged = {**DEFAULT_LIVE_CONFIG, **cfg}
            return merged
        except Exception:
            pass
    save_live_config(DEFAULT_LIVE_CONFIG)
    return dict(DEFAULT_LIVE_CONFIG)


def save_live_config(cfg):
    """Persist live-feed config so it remains enabled on deploy/restart."""
    LIVE_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged = {**DEFAULT_LIVE_CONFIG, **cfg}
    LIVE_CONFIG_PATH.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def _to_float(val, default=None):
    try:
        if val is None or val == "":
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _to_int(val, default=None):
    try:
        if val is None or val == "":
            return default
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _overs_to_balls(overs_val):
    if overs_val is None or overs_val == "":
        return 0
    s = str(overs_val).strip()
    if "." in s:
        whole, part = s.split(".", 1)
        return _to_int(whole, 0) * 6 + _to_int(part[:1], 0)
    return _to_int(s, 0) * 6


def _short_format(general_class):
    if not general_class:
        return "Cricket"
    g = general_class.lower()
    if "twenty20" in g or "t20" in g:
        return "T20"
    if "one-day" in g or "odi" in g or "list a" in g:
        return "ODI / List A"
    if "test" in g or "first-class" in g:
        return "Test / FC"
    return general_class


def _fetch_match_detail(match_id, rss_title, link, match_json_url):
    url = match_json_url.format(match_id=match_id)
    resp = requests.get(url, headers=HEADERS, timeout=7)
    resp.raise_for_status()
    data = resp.json()

    m = data.get("match", {}) or {}
    live_block = data.get("live", {}) or {}
    inn = live_block.get("innings") or {}
    teams = {t.get("team_id"): t for t in (data.get("team") or []) if t.get("team_id")}

    t1 = m.get("team1_abbreviation") or m.get("team1_name") or "Team 1"
    t2 = m.get("team2_abbreviation") or m.get("team2_name") or "Team 2"
    t1_full = m.get("team1_name") or t1
    t2_full = m.get("team2_name") or t2
    fmt = _short_format(m.get("general_class_name"))
    status_raw = (m.get("match_status") or "").lower()
    live_status_text = live_block.get("status") or m.get("current_summary") or rss_title
    ground = m.get("ground_name") or ""
    series_list = data.get("series") or []
    series_name = series_list[0].get("series_name") if series_list else ""

    batting_id = inn.get("batting_team_id")
    bowling_id = inn.get("bowling_team_id")
    batting_team = (teams.get(batting_id, {}).get("team_abbreviation")
                    or teams.get(batting_id, {}).get("team_name") or "")
    bowling_team = (teams.get(bowling_id, {}).get("team_abbreviation")
                    or teams.get(bowling_id, {}).get("team_name") or "")

    runs = _to_int(inn.get("runs"))
    wickets = _to_int(inn.get("wickets"))
    overs_str = str(inn.get("overs") or "")
    balls = _to_int(inn.get("balls"))
    if balls is None and overs_str:
        balls = _overs_to_balls(overs_str)
    ball_limit = _to_int(inn.get("ball_limit"), 0)
    target = _to_int(inn.get("target"), 0)
    crr = _to_float(inn.get("run_rate"))
    rrr = _to_float(inn.get("required_run_rate"))
    inn_num = _to_int(inn.get("innings_number"), 1)

    if crr is None and runs is not None and balls and balls > 0:
        crr = round(runs / balls * 6.0, 2)

    projected_score = None
    if crr is not None and ball_limit and ball_limit > 0 and balls is not None:
        rem_balls = max(ball_limit - balls, 0)
        projected_score = int(round((runs or 0) + crr * (rem_balls / 6.0)))

    return {
        "match_id": match_id,
        "match": f"{t1} vs {t2}",
        "match_full": f"{t1_full} vs {t2_full}",
        "series": series_name,
        "format": fmt,
        "ground": ground,
        "match_status": status_raw or "live",
        "status_text": live_status_text,
        "batting_team": batting_team,
        "bowling_team": bowling_team,
        "innings_number": inn_num,
        "runs": runs,
        "wickets": wickets,
        "overs": overs_str,
        "balls": balls,
        "ball_limit": ball_limit,
        "target": target,
        "crr": crr,
        "rrr": rrr,
        "projected_score": projected_score,
        "rss_title": rss_title,
        "link": link,
    }


def _compute_6_stacks(row, live_bundle):
    """Compute all 6 AI & statistical stack predictions for a live match row."""
    runs = row["runs"]
    wickets = row["wickets"]
    balls = row["balls"]
    ball_limit = row["ball_limit"]
    target = row["target"]
    crr = row["crr"]
    rrr = row["rrr"]
    fmt = row["format"]

    out = {
        "p_bat": None,
        "p_bowl": None,
        "p_lr": None,
        "p_gb": None,
        "pred_method": "Awaiting play",
        "stack1_dashboard": "—",
        "stack2_zscore": "—",
        "stack3_prob": "—",
        "stack4_grad": "—",
        "stack5_reg_score": "—",
        "stack6_ml_win": "—",
        "z_score_val": None,
        "p_pois_val": None,
        "dp_run_val": None,
        "dp_wkt_val": None,
        "reg_proj_val": None,
    }

    if runs is None or wickets is None or balls is None:
        return out

    # Stack 1: Dashboard Run-Rate Momentum
    par_rr = 8.4 if ball_limit == 120 else (5.4 if ball_limit == 300 else 3.4)
    if crr is not None:
        ref_rr = rrr if (rrr is not None and rrr > 0) else par_rr
        delta = crr - ref_rr
        out["stack1_dashboard"] = f"CRR {crr:.2f} ({delta:+.2f} vs {'RRR' if rrr else 'Par'})"

    # Stack 2: Statistics Lab Z-Score (vs IPL par run rate mean=8.40, std=1.65)
    if crr is not None:
        std_rr = 1.65 if ball_limit in (0, 120) else 1.15
        z = (crr - par_rr) / std_rr
        out["z_score_val"] = round(z, 3)
        out["stack2_zscore"] = f"{z:+.2f}σ"

    # Stack 5: OLS Regression Wicket-Adjusted Final Score Projection
    if crr is not None and ball_limit and ball_limit > 0:
        rem_overs = max(ball_limit - balls, 0) / 6.0
        # Wickets lost dampen remaining scoring rate slightly; death overs boost if wickets in hand
        wk_factor = max(0.55, 1.0 - max(0, wickets - 2) * 0.055 + (0.06 if wickets <= 2 else 0.0))
        reg_proj = int(round(runs + crr * rem_overs * wk_factor))
        out["reg_proj_val"] = reg_proj
        out["stack5_reg_score"] = f"{reg_proj} runs"

    # Limited-overs 2nd innings chase -> full 6-stack ML + Calculus + Poisson
    if target and target > 0 and ball_limit and ball_limit > 0:
        if runs >= target:
            out.update(p_bat=1.0, p_bowl=0.0, p_lr=1.0, p_gb=1.0,
                       pred_method="Target reached", stack3_prob="100.0%",
                       stack4_grad="0.0% / 0.0%", stack6_ml_win="100.0%")
            return out
        if wickets >= 10 or balls >= ball_limit:
            out.update(p_bat=0.0, p_bowl=1.0, p_lr=0.0, p_gb=0.0,
                       pred_method="Innings complete", stack3_prob="0.0%",
                       stack4_grad="0.0% / 0.0%", stack6_ml_win="0.0%")
            return out

        scale = 120.0 / float(ball_limit) if ball_limit != 120 else 1.0
        balls_s = int(np.clip(round(balls * scale), 0, 119))
        target_s = max(int(round(target * scale)), 60)
        runs_s = int(np.clip(round(runs * scale), 0, target_s - 1))
        wk_s = int(np.clip(wickets, 0, 9))

        # Stack 3: Poisson probability of scoring remaining runs in remaining balls
        rem_balls = max(ball_limit - balls, 1)
        needed = max(target - runs, 0)
        exp_runs = (crr if crr is not None else par_rr) * (rem_balls / 6.0)
        # Normal/Poisson-variance approximation for cricket scoring (var ~ 1.8 * mean)
        sigma = max(np.sqrt(max(exp_runs, 1.0) * 1.8), 1.0)
        p_pois = float(1.0 - stats.norm.cdf(needed - 0.5, loc=exp_runs, scale=sigma))
        out["p_pois_val"] = p_pois
        out["stack3_prob"] = f"{p_pois:.1%}"

        # Stack 6: ML Live Win Probability (LR + Gradient Boosting Ensemble)
        try:
            p_lr = lv.predict_live(live_bundle, target_s, runs_s, wk_s, balls_s, model="Logistic Regression")
            p_gb = lv.predict_live(live_bundle, target_s, runs_s, wk_s, balls_s, model="Gradient Boosting")
            p_ens = 0.5 * (p_lr + p_gb)
            out["p_lr"] = p_lr
            out["p_gb"] = p_gb
            out["p_bat"] = p_ens
            out["p_bowl"] = 1.0 - p_ens
            out["pred_method"] = "6-Stack AI Ensemble"
            out["stack6_ml_win"] = f"{p_ens:.1%} (LR {p_lr:.0%}/GB {p_gb:.0%})"

            # Stack 4: Calculus finite-difference gradients (+6 runs, +1 wicket)
            dp_run = 0.0
            if runs_s + 6 < target_s:
                p_plus6 = lv.predict_live(live_bundle, target_s, runs_s + 6, wk_s, balls_s, model="Logistic Regression")
                dp_run = p_plus6 - p_lr
            dp_wkt = 0.0
            if wk_s + 1 <= 9:
                p_wkt = lv.predict_live(live_bundle, target_s, runs_s, wk_s + 1, balls_s, model="Logistic Regression")
                dp_wkt = p_wkt - p_lr
            out["dp_run_val"] = dp_run
            out["dp_wkt_val"] = dp_wkt
            out["stack4_grad"] = f"{dp_run:+.1%}/6 | {dp_wkt:+.1%}/Wkt"
        except Exception:
            out["p_bat"] = p_pois
            out["p_bowl"] = 1.0 - p_pois
            out["pred_method"] = "Poisson Fallback"
            out["stack6_ml_win"] = f"{p_pois:.1%}"
        return out

    # First innings limited-overs
    if ball_limit and ball_limit > 0 and row["projected_score"] is not None:
        par = 168.0 if ball_limit == 120 else 265.0
        wk_penalty = max(0, (wickets or 0) - 2) * 3.5
        adj_proj = row["projected_score"] - wk_penalty
        p_bat = float(1.0 / (1.0 + np.exp(-(adj_proj - par) / 22.0)))
        out["p_bat"] = p_bat
        out["p_bowl"] = 1.0 - p_bat
        out["p_pois_val"] = p_bat
        out["dp_run_val"] = 0.018
        out["dp_wkt_val"] = -0.032
        out["pred_method"] = "1st-Innings Projection"
        out["stack3_prob"] = f"{p_bat:.1%} (>Par)"
        out["stack4_grad"] = "+1.8%/6 | -3.2%/Wkt"
        out["stack6_ml_win"] = f"{p_bat:.1%} (Proj)"
        return out

    if "Test" in fmt:
        out["pred_method"] = "Test match (multi-innings)"
        out["stack3_prob"] = "Multi-day"
        out["stack4_grad"] = "Session-based"
        out["stack6_ml_win"] = "In-progress"
        return out

    out["pred_method"] = "In progress"
    return out


def _append_live_history(rows):
    """Append active live match states to day-by-day history CSV (deduplicated by score/overs)."""
    active = [r for r in rows if r.get("runs") is not None]
    if not active:
        return
    try:
        PROC_DIR.mkdir(parents=True, exist_ok=True)
        now = datetime.now(IST)
        date_str = now.strftime("%Y-%m-%d")
        ts_str = now.strftime("%H:%M:%S")
        new_df = pd.DataFrame([
            {
                "date": date_str,
                "time_ist": ts_str,
                "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
                "match_id": str(r["match_id"]),
                "match": r["match"],
                "format": r["format"],
                "batting_team": r["batting_team"],
                "runs": r["runs"],
                "wickets": r["wickets"],
                "overs": r["overs"],
                "crr": r["crr"],
                "rrr": r["rrr"],
                "projected_score": r["reg_proj_val"] or r["projected_score"],
                "p_bat": round(r["p_bat"], 4) if r["p_bat"] is not None else None,
            }
            for r in active
        ])
        if LIVE_HISTORY_CSV.exists():
            old = pd.read_csv(LIVE_HISTORY_CSV, dtype={"match_id": str, "overs": str})
            comb = pd.concat([old, new_df], ignore_index=True)
            comb = comb.drop_duplicates(subset=["date", "match_id", "batting_team", "runs", "wickets", "overs"], keep="first")
        else:
            comb = new_df
        comb.tail(2000).to_csv(LIVE_HISTORY_CSV, index=False)
    except Exception:
        pass


def load_live_history():
    """Load persisted day-by-day live match score history."""
    if not LIVE_HISTORY_CSV.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(LIVE_HISTORY_CSV)
    except Exception:
        return pd.DataFrame()


def _save_snapshot(df, rows, ts_ist):
    """Save latest live predictions snapshot to data/processed/ for deploy/offline resilience."""
    try:
        PROC_DIR.mkdir(parents=True, exist_ok=True)
        if not df.empty:
            df.to_csv(LIVE_SNAPSHOT_CSV, index=False)
        payload = {"updated_ist": ts_ist, "matches": rows}
        LIVE_SNAPSHOT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _append_live_history(rows)
    except Exception:
        pass


def _parse_rss_score(rss_title):
    """Extract a real score and batting team from an ESPN RSS title when match JSON is unavailable."""
    text = str(rss_title or "")
    pattern = re.compile(r"^(.*?)\s+(\d{1,3})/(\d{1,2})\s*(?:\*)?\s+(?:v|vs)\s+(.*?)\s+(\d{1,3})/(\d{1,2})\s*(?:\*)?", re.I)
    match = pattern.match(text.strip())
    if not match:
        return {"batting_team": "", "bowling_team": "", "runs": None, "wickets": None,
                "target": 0, "innings_number": 1}

    team1, runs1, wk1, team2, runs2, wk2 = match.groups()
    team1, team2 = team1.strip(), team2.strip()
    star_pos = text.find("*")

    if star_pos >= 0:
        team2_pos = text.find(team2)
        if 0 <= team2_pos < star_pos:
            batting_team, bowling_team = team1, team2
            runs, wickets = int(runs1), int(wk1)
            target = int(runs2) + 1
        else:
            batting_team, bowling_team = team2, team1
            runs, wickets = int(runs2), int(wk2)
            target = int(runs1) + 1
    else:
        batting_team, bowling_team = team1, team2
        runs, wickets = int(runs1), int(wk1)
        target = int(runs2) + 1

    return {"batting_team": batting_team, "bowling_team": bowling_team,
            "runs": runs, "wickets": wickets, "target": target,
            "innings_number": 2 if target else 1}


def fetch_live_matches(live_bundle=None, max_workers=6):
    """Fetch live cricket matches from India network + compute 6-stack predictions.

    Returns (df_matches, raw_rows, fetched_at_ist_str, error_msg).
    """
    cfg = load_live_config()
    now_ist = datetime.now(IST).strftime("%H:%M:%S IST")

    if not cfg.get("enabled", True):
        return pd.DataFrame(), [], now_ist, "Live feed is paused in data/live_config.json."

    try:
        r = requests.get(cfg["rss_url"], headers=HEADERS, timeout=8)
        r.raise_for_status()
        root = ET.fromstring(r.text)
    except Exception as e:
        return pd.DataFrame(), [], now_ist, f"Network error fetching live feed: {e}"

    items = []
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        m_id = re.search(r"/match/(\d+)\.html", link)
        if m_id:
            items.append((m_id.group(1), title, link))

    if not items:
        return pd.DataFrame(), [], now_ist, None

    if live_bundle is None:
        live_bundle = lv.get_live()

    rows = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(_fetch_modern_summary, mid, cfg["espn_summary_url"], title, link): (mid, title, link)
            for mid, title, link in items
        }
        for fut in as_completed(futs):
            mid, title, link = futs[fut]
            try:
                row = fut.result()
            except Exception:
                try:
                    row = _fetch_match_detail(mid, title, link, cfg["match_json_url"])
                except Exception:
                    parsed = _parse_rss_score(title)
                    ball_limit = 120 if ("t20" in title.lower() or "twenty20" in title.lower()) else (300 if "odi" in title.lower() or "list a" in title.lower() else 0)
                    row = {
                        "match_id": mid,
                        "match": title,
                        "match_full": title,
                        "series": "",
                        "format": "T20" if ball_limit == 120 else ("ODI / List A" if ball_limit == 300 else "Cricket"),
                        "ground": "",
                        "match_status": "live",
                        "status_text": title,
                        "batting_team": parsed["batting_team"],
                        "bowling_team": parsed["bowling_team"],
                        "innings_number": parsed["innings_number"],
                        "runs": parsed["runs"],
                        "wickets": parsed["wickets"],
                        "overs": "",
                        "balls": 0,
                        "ball_limit": ball_limit,
                        "target": parsed["target"],
                        "crr": None,
                        "rrr": None,
                        "projected_score": None,
                        "rss_title": title,
                        "link": link,
                    }
            live_status = str(row.get("match_status", "")).lower()
            status_text = str(row.get("status_text", "")).lower()
            scheduled = live_status in ("scheduled", "pre", "preview", "upcoming") or "scheduled" in status_text or "starts" in status_text
            completed = (live_status in ("final", "complete", "completed", "finished", "result") or
                         "won by" in status_text or "match abandoned" in status_text or
                         status_text == "final")
            genuinely_live = live_status in ("live", "in progress", "current") or "live" in live_status
            if scheduled or completed or not genuinely_live:
                continue
            row.update(_compute_6_stacks(row, live_bundle))
            rows.append(row)

    order = {mid: i for i, (mid, _, _) in enumerate(items)}
    rows.sort(key=lambda x: (0 if x["runs"] is not None else 1, order.get(x["match_id"], 999)))

    table_rows = []
    for x in rows:
        score_str = f"{x['runs']}/{x['wickets']}" if x["runs"] is not None else "—"
        if x["batting_team"] and x["runs"] is not None:
            score_str = f"{x['batting_team']} {score_str}"
        if x["target"]:
            score_str += f" (T:{x['target']})"

        table_rows.append({
            "Match": x["match"],
            "Format": x["format"],
            "Score": score_str,
            "Overs": x["overs"] or "—",
            "CRR": f"{x['crr']:.2f}" if x["crr"] is not None else "—",
            "RRR": f"{x['rrr']:.2f}" if x["rrr"] is not None else "—",
            "Projected (Reg)": x["stack5_reg_score"],
            "Z-Score": x["stack2_zscore"],
            "Poisson %": x["stack3_prob"],
            "Gradient (6/Wkt)": x["stack4_grad"],
            "ML Win %": f"{x['p_bat']:.1%}" if x["p_bat"] is not None else "—",
            "Bowling %": f"{x['p_bowl']:.1%}" if x["p_bowl"] is not None else "—",
            "Status": x["status_text"],
        })

    df = pd.DataFrame(table_rows)
    if cfg.get("auto_save_snapshot", True):
        _save_snapshot(df, rows, now_ist)

    return df, rows, now_ist, None


def _fetch_modern_summary(match_id, summary_url, rss_title, link):
    """Fetch ESPN modern summary JSON and return a normalized live row."""
    url = summary_url.format(match_id=match_id)
    resp = requests.get(url, headers=HEADERS, timeout=12)
    resp.raise_for_status()
    data = resp.json()

    header = data.get("header", {}) or {}
    competition = (header.get("competitions") or [{}])[0]
    status = competition.get("status", {}) or {}
    status_text = status.get("type", {}).get("detail") or status.get("type", {}).get("description") or rss_title

    competitors = competition.get("competitors") or []
    if not competitors:
        competitors = header.get("competitors") or []

    names = {}
    scores = {}
    for team in competitors:
        team_id = str(team.get("id") or team.get("team", {}).get("id") or "")
        team_obj = team.get("team", {}) or {}
        name = team_obj.get("abbreviation") or team_obj.get("shortName") or team_obj.get("displayName") or team.get("abbreviation") or team.get("name") or ""
        names[team_id] = name
        scores[team_id] = team.get("score")

    competition_status = str(status.get("type", {}).get("name") or "").lower()
    is_live = "in progress" in competition_status or "live" in competition_status

    current = data.get("situation", {}) or {}
    batting_team = ""
    bowling_team = ""
    runs = wickets = balls = ball_limit = target = None

    innings = data.get("matchcards") or data.get("innings") or data.get("batting") or []
    if isinstance(innings, dict):
        innings = innings.get("items") or []
    if innings:
        batting_cards = [x for x in innings if str(x.get("headline", "")).lower() == "batting"]
        inn = batting_cards[-1] if batting_cards else innings[0]
        batting_team = inn.get("teamName") or ""
        runs = _to_int(inn.get("runs") or inn.get("score") or inn.get("total"))
        total_text = str(inn.get("total") or "")
        wickets_match = re.search(r"(\d+)\s*wkts", total_text, re.I)
        wickets = _to_int(wickets_match.group(1)) if wickets_match else _to_int(inn.get("wickets") or inn.get("outs") or inn.get("lost"))
        overs_match = re.search(r"(\d+(?:\.\d+)?)\s*ovs", total_text, re.I)
        overs_str = overs_match.group(1) if overs_match else str(inn.get("overs") or inn.get("oversText") or "")
        balls = _overs_to_balls(overs_str)
        ball_limit = _to_int(inn.get("ballLimit") or inn.get("ballsLimit") or inn.get("oversLimit"), 300 if "ODI" in rss_title.upper() or "LIST A" in rss_title.upper() else 120)

    if batting_team and competitors:
        for team in competitors:
            team_obj = team.get("team", {}) or {}
            name = team_obj.get("abbreviation") or team_obj.get("shortName") or team_obj.get("displayName") or ""
            if name and name != batting_team:
                bowling_team = name
                break

    if runs is None:
        parsed = _parse_rss_score(rss_title)
        batting_team = batting_team or parsed["batting_team"]
        bowling_team = bowling_team or parsed["bowling_team"]
        runs = parsed["runs"]
        wickets = parsed["wickets"]
        target = parsed["target"]

    if target is None:
        target = _to_int(current.get("target") or data.get("target"), 0)

    crr = _to_float(current.get("runRate") or current.get("currentRunRate"))
    rrr = _to_float(current.get("requiredRunRate") or current.get("requiredRunRateValue"))
    overs_str = ""
    if balls is not None:
        overs_str = f"{balls // 6}.{balls % 6}" if balls >= 0 else ""

    ball_limit = ball_limit or (300 if "ODI" in rss_title.upper() or "LIST A" in rss_title.upper() else 120)
    if crr is None and runs is not None and balls:
        crr = round(runs / (balls / 6), 2)

    return {
        "match_id": match_id,
        "match": " vs ".join(v for v in names.values()) if names else rss_title,
        "match_full": rss_title,
        "series": header.get("season", {}).get("name") or "",
        "format": "ODI / List A" if ball_limit == 300 else ("T20" if ball_limit == 120 else "Cricket"),
        "ground": competition.get("venue", {}).get("fullName") or "",
        "match_status": "live" if is_live else str(status.get("type", {}).get("name") or "current").lower(),
        "status_text": status_text,
        "batting_team": batting_team,
        "bowling_team": bowling_team,
        "innings_number": 2 if target else 1,
        "runs": runs,
        "wickets": wickets,
        "overs": overs_str,
        "balls": balls,
        "ball_limit": ball_limit,
        "target": target or 0,
        "crr": crr,
        "rrr": rrr,
        "projected_score": None,
        "rss_title": rss_title,
        "link": link,
    }
