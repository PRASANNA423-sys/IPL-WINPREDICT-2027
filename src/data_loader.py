"""Loading raw Cricsheet data and the processed tables.

Raw data stays untouched in data/raw/ipl_csv2.zip. Source and licence:
Cricsheet (https://cricsheet.org), data under the Open Data Commons
Attribution License (ODC-By 1.0). Please keep this attribution.
"""
import csv
import io
import urllib.request
import zipfile

import pandas as pd

from .config import DATA_URL, PLAYER_CSV_2026, PROC_DIR, RAW_ZIP

PROCESSED_FILES = {
    "matches": "matches.csv",
    "innings": "innings.csv",
    "batting": "batting_innings.csv",
    "bowling": "bowling_innings.csv",
    "deliveries": "deliveries_clean.csv.gz",
    "lineups": "lineups.csv",
}


def ensure_raw_zip():
    """Make sure data/raw/ipl_csv2.zip exists; try downloading if it does not."""
    if RAW_ZIP.exists():
        return RAW_ZIP
    RAW_ZIP.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(DATA_URL, RAW_ZIP)
    except Exception as exc:  # network blocked, offline, etc.
        raise FileNotFoundError(
            f"Raw dataset not found at {RAW_ZIP} and download failed ({exc}).\n"
            f"Download {DATA_URL} manually and save it as data/raw/ipl_csv2.zip") from exc
    return RAW_ZIP


def read_raw_deliveries():
    """Ball-by-ball file `all_matches.csv` (one row per delivery)."""
    with zipfile.ZipFile(ensure_raw_zip()) as z:
        with z.open("all_matches.csv") as f:
            return pd.read_csv(f, low_memory=False, dtype={"season": str})


def read_raw_info():
    """Parse every `<id>_info.csv` file into one dict per match.

    Info files are key/value rows: `info,<key>,<value...>`. Repeated keys
    (team, umpire, player) become lists.
    """
    out = []
    with zipfile.ZipFile(ensure_raw_zip()) as z:
        for name in z.namelist():
            if not name.endswith("_info.csv"):
                continue
            rec = {"match_id": int(name.split("_")[0])}
            for row in csv.reader(io.TextIOWrapper(z.open(name), encoding="utf-8")):
                if len(row) < 3 or row[0] != "info":
                    continue
                key, vals = row[1], row[2:]
                if key in ("team", "umpire"):
                    rec.setdefault(key, []).append(vals[0])
                elif key == "player":
                    rec.setdefault("players", []).append((vals[0], vals[1]))
                elif key in ("registry", "tv_umpire", "reserve_umpire", "match_referee"):
                    continue
                elif key in ("target_runs", "target_overs"):
                    rec.setdefault(key, vals[-1])  # keep first (innings-2 target)
                else:
                    rec.setdefault(key, vals[0])
            out.append(rec)
    return out


def processed_exists():
    return all((PROC_DIR / f).exists() for f in PROCESSED_FILES.values())


def load(name):
    """Load one processed table; builds all of them first if missing."""
    if not processed_exists():
        from .preprocessing import build_all
        build_all()
    path = PROC_DIR / PROCESSED_FILES[name]
    df = pd.read_csv(path, low_memory=False)
    for c in ("date",):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


def load_external_player_stats_2026():
    """Load the project-copied external cricket player CSV and keep only valid 2026 rows.

    This CSV is player-level statistics; it is not a Cricsheet match/delivery table.
    """
    if not PLAYER_CSV_2026.exists():
        return pd.DataFrame()
    df = pd.read_csv(PLAYER_CSV_2026, low_memory=False)
    year = pd.to_numeric(df.get("Year"), errors="coerce") if "Year" in df.columns else pd.Series(dtype=float)
    return df.assign(Year=year).loc[year.eq(2026)].copy().reset_index(drop=True)
