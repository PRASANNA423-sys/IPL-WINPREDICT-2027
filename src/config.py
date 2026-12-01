"""Project-wide paths, colours and canonical naming rules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "saved"
RAW_ZIP = RAW_DIR / "ipl_csv2.zip"
PLAYER_CSV_2026 = RAW_DIR / "cricket_data_2026.csv"
DATA_URL = "https://cricsheet.org/downloads/ipl_csv2.zip"

COL = dict(bg="#090A0C", bg2="#101114", card="#17191E", border="#292C33",
           text="#F5F5F5", muted="#A1A1AA", lime="#B6F45C", blue="#55A6FF",
           purple="#A78BFA", orange="#FF914D")
PALETTE = [COL["lime"], COL["blue"], COL["purple"], COL["orange"],
           "#F472B6", "#2DD4BF", "#FACC15", "#94A3B8"]

# Same franchise, renamed over time. Deccan Chargers, Gujarat Lions, Kochi and
# Pune sides are DIFFERENT franchises and are deliberately kept separate.
TEAM_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
}
TEAM_ABBR = {
    "Chennai Super Kings": "CSK", "Mumbai Indians": "MI",
    "Royal Challengers Bengaluru": "RCB", "Kolkata Knight Riders": "KKR",
    "Delhi Capitals": "DC", "Punjab Kings": "PBKS", "Rajasthan Royals": "RR",
    "Sunrisers Hyderabad": "SRH", "Gujarat Titans": "GT",
    "Lucknow Super Giants": "LSG", "Deccan Chargers": "DCH",
    "Gujarat Lions": "GL", "Kochi Tuskers Kerala": "KTK",
    "Pune Warriors": "PWI", "Rising Pune Supergiants": "RPS",
}

# Several spellings of the same ground exist in Cricsheet.
_V = {
    "Arun Jaitley Stadium (Delhi)": ["Arun Jaitley Stadium, Delhi", "Arun Jaitley Stadium", "Feroz Shah Kotla"],
    "Brabourne Stadium (Mumbai)": ["Brabourne Stadium, Mumbai", "Brabourne Stadium"],
    "Dr DY Patil Sports Academy (Mumbai)": ["Dr DY Patil Sports Academy, Mumbai", "Dr DY Patil Sports Academy"],
    "YSR ACA-VDCA Stadium (Visakhapatnam)": ["Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam", "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium"],
    "Eden Gardens (Kolkata)": ["Eden Gardens, Kolkata", "Eden Gardens"],
    "HPCA Stadium (Dharamsala)": ["Himachal Pradesh Cricket Association Stadium, Dharamsala", "Himachal Pradesh Cricket Association Stadium"],
    "M Chinnaswamy Stadium (Bengaluru)": ["M Chinnaswamy Stadium, Bengaluru", "M Chinnaswamy Stadium", "M.Chinnaswamy Stadium"],
    "MA Chidambaram Stadium (Chennai)": ["MA Chidambaram Stadium, Chepauk, Chennai", "MA Chidambaram Stadium, Chepauk", "MA Chidambaram Stadium"],
    "Mullanpur Stadium (New Chandigarh)": ["Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur", "Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh"],
    "MCA Stadium (Pune)": ["Maharashtra Cricket Association Stadium, Pune", "Maharashtra Cricket Association Stadium"],
    "Narendra Modi Stadium (Ahmedabad)": ["Narendra Modi Stadium, Ahmedabad", "Sardar Patel Stadium, Motera"],
    "PCA IS Bindra Stadium (Mohali)": ["Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh", "Punjab Cricket Association IS Bindra Stadium, Mohali", "Punjab Cricket Association IS Bindra Stadium", "Punjab Cricket Association Stadium, Mohali"],
    "Rajiv Gandhi Intl Stadium (Hyderabad)": ["Rajiv Gandhi International Stadium, Uppal, Hyderabad", "Rajiv Gandhi International Stadium, Uppal", "Rajiv Gandhi International Stadium"],
    "Sawai Mansingh Stadium (Jaipur)": ["Sawai Mansingh Stadium, Jaipur", "Sawai Mansingh Stadium"],
    "Shaheed Veer Narayan Singh Stadium (Raipur)": ["Shaheed Veer Narayan Singh International Stadium, Raipur", "Shaheed Veer Narayan Singh International Stadium"],
    "Wankhede Stadium (Mumbai)": ["Wankhede Stadium, Mumbai", "Wankhede Stadium"],
    "Ekana Stadium (Lucknow)": ["Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow"],
    "Barsapara Stadium (Guwahati)": ["Barsapara Cricket Stadium, Guwahati"],
    "VCA Stadium (Nagpur)": ["Vidarbha Cricket Association Stadium, Jamtha"],
    "Sheikh Zayed Stadium (Abu Dhabi)": ["Zayed Cricket Stadium, Abu Dhabi", "Sheikh Zayed Stadium"],
    "Dubai Intl Cricket Stadium": ["Dubai International Cricket Stadium"],
}
VENUE_MAP = {raw: canon for canon, raws in _V.items() for raw in raws}


def canon_team(name):
    return TEAM_MAP.get(name, name) if isinstance(name, str) else name


def canon_venue(name):
    return VENUE_MAP.get(name, name) if isinstance(name, str) else name
