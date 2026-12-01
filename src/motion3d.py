"""
Cricdit 3D Motion Graphics Engine — Senior-Level WebGL-inspired 3D UI/UX system.
Provides the full 3D hero dashboard, particle field, glassmorphism depth cards,
animated prediction meters, and 3D canvas charts for every page.
"""
import json
import streamlit.components.v1 as components


def _css_3d_system():
    """Return full CSS3 3D design system injected into every page."""
    return """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
:root {
  --lime:    #B6F45C;
  --blue:    #55A6FF;
  --purple:  #A78BFA;
  --orange:  #FF914D;
  --bg:      #090A0C;
  --bg2:     #0E1116;
  --card:    #13161C;
  --muted:   #A1A1AA;
  --text:    #F5F5F5;
  --border:  rgba(255,255,255,0.08);
  --ease-spring: cubic-bezier(0.22, 1, 0.36, 1);
  --ease-expo:   cubic-bezier(0.16, 1, 0.3, 1);
  --ease-back:   cubic-bezier(0.34, 1.56, 0.64, 1);
}

/* Global 3D perspective context */
html, body, [class*="css"] {
  font-family: 'Inter', system-ui, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.block-container { padding-top: 1.4rem; max-width: 1360px; }

/* Page entrance animation */
.main .block-container {
  animation: pageEnter 0.6s var(--ease-expo) both;
}
@keyframes pageEnter {
  from { opacity: 0; transform: translateY(16px); }
  to   { opacity: 1; transform: translateY(0); }
}

/* 3D Title system */
h1 {
  font-weight: 900; letter-spacing: -0.04em;
  animation: titleDrop 0.55s var(--ease-back) both;
  transform-origin: left center;
}
@keyframes titleDrop {
  from { opacity: 0; transform: translateY(-18px) rotateX(28deg) scale(0.96); }
  to   { opacity: 1; transform: translateY(0)     rotateX(0deg)  scale(1); }
}
h2, h3 { font-weight: 700; letter-spacing: -0.02em; }

/* 3D Sidebar */
[data-testid="stSidebar"] {
  background: linear-gradient(170deg, #0a0c10 0%, #0e1118 60%, #0c0f15 100%);
  border-right: 1px solid rgba(182,244,92,0.12);
  box-shadow: 4px 0 32px rgba(0,0,0,0.5);
}
[data-testid="stSidebarNav"] a {
  border-radius: 10px; position: relative; overflow: hidden;
  transition: transform 0.22s var(--ease-expo), background 0.2s ease, color 0.2s ease;
}
[data-testid="stSidebarNav"] a::before {
  content: ''; position: absolute; inset: 0;
  background: linear-gradient(90deg, rgba(182,244,92,0.12), transparent);
  transform: translateX(-100%); transition: transform 0.3s var(--ease-expo);
}
[data-testid="stSidebarNav"] a:hover { transform: translateX(4px); }
[data-testid="stSidebarNav"] a:hover::before { transform: translateX(0); }

/* 3D Metric Cards */
[data-testid="stMetric"] {
  background: linear-gradient(145deg, #15181f, #1b1f2a);
  border: 1px solid rgba(255,255,255,0.08);
  box-shadow:
    inset 0 1px 0 rgba(255,255,255,0.07),
    0 1px  2px rgba(0,0,0,0.5),
    0 4px 12px rgba(0,0,0,0.35),
    0 0   0px 0px rgba(182,244,92,0);
  border-radius: 14px; padding: 14px 16px;
  font-variant-numeric: tabular-nums;
  transform: perspective(600px) rotateX(0deg) rotateY(0deg) scale(1);
  transform-style: preserve-3d;
  transition:
    transform 0.3s var(--ease-spring),
    box-shadow 0.3s var(--ease-spring),
    border-color 0.3s ease;
  animation: cardRise 0.5s var(--ease-spring) both;
}
[data-testid="column"]:nth-child(1) [data-testid="stMetric"] { animation-delay: 0.05s; }
[data-testid="column"]:nth-child(2) [data-testid="stMetric"] { animation-delay: 0.10s; }
[data-testid="column"]:nth-child(3) [data-testid="stMetric"] { animation-delay: 0.15s; }
[data-testid="column"]:nth-child(4) [data-testid="stMetric"] { animation-delay: 0.20s; }
[data-testid="column"]:nth-child(5) [data-testid="stMetric"] { animation-delay: 0.25s; }
@keyframes cardRise {
  from { opacity: 0; transform: perspective(600px) rotateX(18deg) translateY(14px) scale(0.95); }
  to   { opacity: 1; transform: perspective(600px) rotateX(0deg)  translateY(0)    scale(1); }
}
[data-testid="stMetric"]:hover {
  transform: perspective(600px) rotateX(-3deg) rotateY(1deg) translateY(-3px) scale(1.012);
  border-color: rgba(182,244,92,0.5);
  box-shadow:
    inset 0 1px 0 rgba(255,255,255,0.1),
    0 2px  4px rgba(0,0,0,0.5),
    0 12px 28px rgba(0,0,0,0.5),
    0 0 20px 2px rgba(182,244,92,0.08);
}
[data-testid="stMetricLabel"] p { color: var(--muted); font-size: 0.77rem; font-weight: 500; }
[data-testid="stMetricValue"]   { font-variant-numeric: tabular-nums; }

/* 3D Plotly Chart Containers */
[data-testid="stPlotlyChart"] {
  background: linear-gradient(145deg, #12151b, #181c24);
  border: 1px solid rgba(255,255,255,0.07);
  box-shadow:
    inset 0 1px 0 rgba(255,255,255,0.05),
    0 4px 24px rgba(0,0,0,0.4);
  border-radius: 16px; padding: 8px;
  transform: perspective(1000px) rotateX(0deg) scale(1);
  transform-style: preserve-3d;
  transition:
    transform  0.32s var(--ease-expo),
    box-shadow 0.32s var(--ease-expo),
    border-color 0.32s ease;
  animation: chartRise 0.6s var(--ease-spring) both 0.08s;
}
@keyframes chartRise {
  from { opacity: 0; transform: perspective(1000px) rotateX(10deg) translateY(10px); }
  to   { opacity: 1; transform: perspective(1000px) rotateX(0deg)  translateY(0); }
}
[data-testid="stPlotlyChart"]:hover {
  transform: perspective(1000px) rotateX(-1.5deg) translateY(-2px) scale(1.004);
  border-color: rgba(85,166,255,0.4);
  box-shadow:
    inset 0 1px 0 rgba(255,255,255,0.08),
    0 8px 32px rgba(0,0,0,0.5),
    0 0  28px 2px rgba(85,166,255,0.06);
}

/* 3D Buttons */
.stButton > button {
  border-radius: 10px; font-weight: 600;
  transform: perspective(300px) rotateX(0deg) scale(1);
  transition: transform 0.18s var(--ease-expo), box-shadow 0.18s ease;
}
.stButton > button:hover {
  transform: perspective(300px) rotateX(-4deg) translateY(-2px) scale(1.03);
  box-shadow: 0 8px 20px rgba(0,0,0,0.4), 0 0 12px rgba(182,244,92,0.15);
}
.stButton > button:active { transform: scale(0.96) translateY(1px); }

/* 3D Expander */
[data-testid="stExpander"] {
  border: 1px solid rgba(255,255,255,0.07);
  border-radius: 14px; overflow: hidden;
  background: linear-gradient(150deg, rgba(19,22,28,0.9), rgba(22,27,36,0.9));
  backdrop-filter: blur(12px);
  animation: cardRise 0.5s var(--ease-spring) both;
}

/* 3D DataFrame */
[data-testid="stDataFrame"] {
  border-radius: 14px; overflow: hidden;
  box-shadow: 0 4px 20px rgba(0,0,0,0.4);
  animation: cardRise 0.5s var(--ease-spring) both 0.1s;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
  transition: transform 0.2s var(--ease-expo), color 0.2s ease;
}
.stTabs [data-baseweb="tab"]:hover { transform: translateY(-2px); }

/* Shared Brand & Status Classes */
.cricdit-brand {
  display: flex; align-items: center; gap: 10px; padding: 10px 12px; margin-bottom: 8px;
  border-radius: 12px;
  background: linear-gradient(135deg, rgba(182,244,92,0.09), rgba(85,166,255,0.05));
  border: 1px solid rgba(182,244,92,0.22);
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.06);
}
.cricdit-wordmark { font-size: 1.1rem; font-weight: 900; letter-spacing: -0.04em; color: #F5F5F5; }
.cricdit-sub { font-size: 0.68rem; color: var(--muted); letter-spacing: 0.05em; text-transform: uppercase; }
.wave-eq { display: inline-flex; align-items: flex-end; gap: 3px; height: 16px; margin-left: 6px; }
.wave-eq span { width: 3px; border-radius: 2px; background: var(--lime); transform-origin: bottom; animation: waveBar 1.1s ease-in-out infinite; }
.wave-eq span:nth-child(2) { animation-delay: 0.18s; background: var(--blue); }
.wave-eq span:nth-child(3) { animation-delay: 0.36s; }
.wave-eq span:nth-child(4) { animation-delay: 0.54s; background: var(--orange); }
@keyframes waveBar {
  0%, 100% { height: 5px; opacity: 0.5; }
  50%       { height: 16px; opacity: 1; }
}

@keyframes livePulse {
  0%  { box-shadow: 0 0 0 0 rgba(182,244,92,0.7); transform: scale(1); }
  50% { transform: scale(1.2); }
  70% { box-shadow: 0 0 0 9px rgba(182,244,92,0); }
  100%{ box-shadow: 0 0 0 0 rgba(182,244,92,0); transform: scale(1); }
}
.live-dot {
  width: 8px; height: 8px; border-radius: 50%; background: var(--lime); flex-shrink: 0;
  animation: livePulse 1.6s infinite;
}
.live-pill {
  display: inline-flex; align-items: center; gap: 8px; padding: 4px 12px; border-radius: 99px;
  background: rgba(182,244,92,0.1); border: 1px solid rgba(182,244,92,0.5);
  color: var(--lime); font-size: 0.72rem; font-weight: 700; letter-spacing: 0.05em;
}
.motion-hero {
  background: linear-gradient(130deg, #0d1017, #131824, #0f1420, #12161e);
  background-size: 300% 300%;
  animation: ambientSweep 14s ease infinite, pageEnter 0.5s var(--ease-expo) both;
  border: 1px solid rgba(255,255,255,0.09);
  box-shadow:
    inset 0 1px 0 rgba(255,255,255,0.06),
    0 24px 48px rgba(0,0,0,0.5);
  border-radius: 20px; padding: 24px 28px; margin-bottom: 18px;
}
@keyframes ambientSweep {
  0%  { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
  100%{ background-position: 0% 50%; }
}
.tag { display:inline-block; padding:2px 10px; border-radius:99px; font-size:0.72rem; font-weight:600; border:1px solid var(--border); color:var(--muted); margin-right:6px; }
.tag.real   { color:var(--bg); background:var(--lime);   border-color:var(--lime); }
.tag.edu    { color:var(--bg); background:var(--orange); border-color:var(--orange); }
.tag.ml     { color:var(--bg); background:var(--blue);   border-color:var(--blue); }
.interp { border-left: 3px solid var(--lime); background: var(--card); padding: 10px 14px; border-radius: 0 10px 10px 0; color: var(--text); margin: 6px 0 14px 0; }
.small { color: var(--muted); font-size: 0.85rem; }
hr { border-color: rgba(255,255,255,0.07); }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
  }
}
</style>
"""


def hero_3d_widget(active_rows):
    """
    Senior-level 3D hero widget:
    - Scrolling live ticker with all matches
    - WebGL-inspired particle field background (pure Canvas/JS)
    - 3D rotating cricket ball with shadow + specular
    - 3D glassmorphism prediction cards with mouse-parallax tilt
    - Animated progress arc gauge (AI Win %)
    - Animated over-by-over sparkline canvas chart
    - Fan Pulse reaction bar
    """
    sel     = active_rows[0] if active_rows else {}
    matches = active_rows[:3]

    cards_json = json.dumps([{
        "match":   r.get("match", "Live Match"),
        "bat":     r.get("batting_team") or "BAT",
        "runs":    int(r.get("runs") or 0),
        "wkts":    int(r.get("wickets") or 0),
        "overs":   str(r.get("overs") or "0.0"),
        "crr":     float(r.get("crr") or 0.0),
        "pwin":    float(r.get("p_bat") if r.get("p_bat") is not None else 0.5) * 100,
        "proj":    int(r.get("reg_proj_val") or r.get("projected_score") or r.get("runs") or 0),
        "fmt":     r.get("format", "T20"),
        "verdict": "Chasing team wins" if (r.get("p_bat") or 0.5) >= 0.5 else "Bowling team wins",
    } for r in matches]) if matches else "[]"

    # Ticker text — all matches in one line
    ticker_parts = []
    for r in active_rows:
        name  = r.get("match", "Match")
        score = f"{r.get('batting_team','')}: {r.get('runs',0)}/{r.get('wickets',0)} ({r.get('overs','0.0')} ov)"
        ticker_parts.append(f"🏏 {name}  {score}")
    ticker_text = "   •   ".join(ticker_parts) if ticker_parts else "🏏 cricdit LIVE • India Network • Waiting for matches..."

    top   = sel
    p_win = float(top.get("p_bat") if top.get("p_bat") is not None else 0.5) * 100.0
    runs  = int(top.get("runs") or 0)
    proj  = int(top.get("reg_proj_val") or top.get("projected_score") or runs)
    crr   = float(top.get("crr") or 0.0)
    n_matches = len(active_rows)

    html = f"""<!DOCTYPE html>
<html>
<head>
<style>
  *{{ box-sizing:border-box; font-family:'Inter',system-ui,sans-serif; }}
  html,body{{ margin:0; background:transparent; color:#F5F5F5; overflow:hidden; }}

  /* ── TICKER ─────────────────────────────────────── */
  .ticker-wrap{{
    width:100%; background:rgba(182,244,92,0.07);
    border-bottom:1px solid rgba(182,244,92,0.18);
    overflow:hidden; padding:5px 0; margin-bottom:0;
  }}
  .ticker-inner{{
    display:inline-block; white-space:nowrap;
    animation: tickerScroll 32s linear infinite;
    font-size:12px; color:#B6F45C; font-weight:600; letter-spacing:0.03em;
    padding-left:100%;
  }}
  @keyframes tickerScroll{{
    0%  {{ transform:translateX(0); }}
    100%{{ transform:translateX(-50%); }}
  }}

  /* ── OUTER CONTAINER ─────────────────────────────── */
  #outer{{ position:relative; width:100%; height:580px; border-radius:20px; overflow:hidden; }}
  #bg{{ position:absolute; inset:0; }}
  #particles{{ position:absolute; inset:0; border-radius:20px; }}

  /* ── MAIN UI LAYER ───────────────────────────────── */
  #ui{{
    position:absolute; inset:0; padding:18px 20px 14px; display:flex;
    flex-direction:column; gap:12px; z-index:10; pointer-events:none;
  }}

  /* ── HEADER ROW ──────────────────────────────────── */
  .row1{{ display:flex; gap:14px; align-items:flex-start; }}
  .ball-wrap{{ flex-shrink:0; position:relative; }}
  .hero-title{{ flex:1; }}
  .hero-title h2{{
    font-weight:900; font-size:1.45rem; letter-spacing:-0.03em; margin:0 0 3px 0;
    background:linear-gradient(90deg,#fff 0%,#B6F45C 45%,#55A6FF 100%);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
  }}
  .hero-title p{{ font-size:11.5px; color:#A1A1AA; margin:0 0 6px 0; }}
  .pill{{
    display:inline-flex; align-items:center; gap:7px; padding:3px 10px; border-radius:99px;
    background:rgba(182,244,92,0.1); border:1px solid rgba(182,244,92,0.45);
    color:#B6F45C; font-size:11px; font-weight:700; letter-spacing:0.04em; margin-bottom:8px;
  }}
  .dot{{ width:7px; height:7px; border-radius:50%; background:#B6F45C; animation:pulse 1.6s infinite; }}
  @keyframes pulse{{
    0%{{box-shadow:0 0 0 0 rgba(182,244,92,0.7);}}
    70%{{box-shadow:0 0 0 8px rgba(182,244,92,0);}}
    100%{{box-shadow:0 0 0 0 rgba(182,244,92,0);}}
  }}

  /* ── STAT BADGES ─────────────────────────────────── */
  .badges{{ display:flex; gap:8px; flex-wrap:wrap; margin-top:4px; }}
  .badge{{
    padding:3px 10px; border-radius:8px; font-size:11px; font-weight:600;
    background:rgba(255,255,255,0.07); border:1px solid rgba(255,255,255,0.1);
    color:#E4E4E7;
  }}
  .badge.lime{{ background:rgba(182,244,92,0.12); border-color:rgba(182,244,92,0.3); color:#B6F45C; }}
  .badge.blue{{ background:rgba(85,166,255,0.12); border-color:rgba(85,166,255,0.3); color:#55A6FF; }}

  /* ── GAUGE ───────────────────────────────────────── */
  .gauge-wrap{{
    width:138px; flex-shrink:0;
    background:linear-gradient(145deg,rgba(255,255,255,0.055),rgba(255,255,255,0.015));
    border:1px solid rgba(255,255,255,0.1);
    backdrop-filter:blur(14px); border-radius:16px;
    padding:10px 8px; display:flex; flex-direction:column; align-items:center;
  }}
  .gauge-title{{ font-size:9.5px; color:#A1A1AA; font-weight:600; letter-spacing:0.05em;
    text-transform:uppercase; margin-bottom:4px; }}
  canvas{{ display:block; }}

  /* ── CARDS ROW ───────────────────────────────────── */
  .row2{{ display:flex; gap:12px; flex:1; min-height:0; }}
  .cards{{ display:flex; gap:10px; flex:1; min-width:0; }}
  .gcard{{
    flex:1; min-width:0;
    background:linear-gradient(145deg,rgba(255,255,255,0.055),rgba(255,255,255,0.02));
    border:1px solid rgba(255,255,255,0.1);
    box-shadow:inset 0 1px 0 rgba(255,255,255,0.08),0 8px 24px rgba(0,0,0,0.5);
    backdrop-filter:blur(14px);
    border-radius:16px; padding:12px 13px; pointer-events:all; cursor:default;
    transform-style:preserve-3d; transition:transform 0.1s ease,box-shadow 0.1s ease;
    display:flex; flex-direction:column; gap:5px;
  }}
  .gcard.active{{ border-color:rgba(182,244,92,0.4); box-shadow:inset 0 1px 0 rgba(255,255,255,0.1),0 8px 24px rgba(0,0,0,0.5),0 0 20px 2px rgba(182,244,92,0.08); }}
  .gc-match{{ font-size:10.5px; color:#A1A1AA; font-weight:600; letter-spacing:0.04em; text-transform:uppercase; }}
  .gc-score{{ font-size:1.5rem; font-weight:800; letter-spacing:-0.03em; font-variant-numeric:tabular-nums; line-height:1; }}
  .gc-overs{{ font-size:10.5px; color:#A1A1AA; }}
  .gc-bar-wrap{{ height:5px; background:rgba(255,255,255,0.1); border-radius:99px; overflow:hidden; }}
  .gc-bar{{ height:100%; border-radius:99px; background:linear-gradient(90deg,#55A6FF,#B6F45C); transition:width 1.4s cubic-bezier(0.16,1,0.3,1); }}
  .gc-label{{ font-size:10px; display:flex; justify-content:space-between; color:#E4E4E7; }}
  .gc-verdict{{ font-size:10.5px; font-weight:700; color:#B6F45C; }}
  .gc-proj{{ font-size:10px; color:#A1A1AA; }}

  /* ── SPARKLINE PANEL ─────────────────────────────── */
  .spark-wrap{{
    width:168px; flex-shrink:0;
    background:linear-gradient(145deg,rgba(255,255,255,0.045),rgba(255,255,255,0.01));
    border:1px solid rgba(255,255,255,0.08);
    backdrop-filter:blur(14px); border-radius:16px;
    padding:10px 10px 8px; display:flex; flex-direction:column; gap:4px;
  }}
  .spark-title{{ font-size:9.5px; color:#A1A1AA; font-weight:600; letter-spacing:0.05em; text-transform:uppercase; }}
  .spark-val{{ font-size:1.1rem; font-weight:800; color:#B6F45C; font-variant-numeric:tabular-nums; }}
  .spark-sub{{ font-size:9.5px; color:#A1A1AA; }}

  /* ── FAN PULSE BAR ───────────────────────────────── */
  .fan-bar{{
    display:flex; align-items:center; justify-content:space-between; gap:10px;
    background:linear-gradient(135deg,rgba(14,17,22,0.9),rgba(18,22,30,0.9));
    border:1px solid rgba(255,255,255,0.08); border-radius:12px;
    padding:8px 14px; pointer-events:all;
  }}
  .fan-label{{ font-size:11.5px; color:#A1A1AA; }}
  .fan-label b{{ color:#F5F5F5; }}
  .fbtn{{
    display:inline-flex; align-items:center; gap:5px;
    padding:5px 12px; border-radius:99px; border:none; cursor:pointer;
    font-size:12px; font-weight:700;
    transition:transform 0.16s cubic-bezier(0.16,1,0.3,1),opacity 0.16s ease;
  }}
  .fbtn:hover{{ transform:translateY(-2px) scale(1.05); opacity:0.9; }}
  .fbtn:active{{ transform:scale(0.93); }}
  .fbtn.g{{ background:rgba(182,244,92,0.15); color:#B6F45C; border:1px solid rgba(182,244,92,0.4); }}
  .fbtn.o{{ background:rgba(255,145,77,0.15); color:#FF914D; border:1px solid rgba(255,145,77,0.4); }}
  .fbtn.b{{ background:rgba(85,166,255,0.15); color:#55A6FF; border:1px solid rgba(85,166,255,0.4); }}
  .particle{{
    position:fixed; pointer-events:none; font-size:19px;
    animation:flyUp 1.1s cubic-bezier(0.16,1,0.3,1) forwards;
  }}
  @keyframes flyUp{{
    0%{{transform:translateY(0) scale(0.7) rotate(0deg);opacity:1;}}
    100%{{transform:translateY(-64px) scale(1.4) rotate(18deg);opacity:0;}}
  }}
  @keyframes fadeUp{{
    from{{opacity:0;transform:translateY(10px);}}
    to{{opacity:1;transform:translateY(0);}}
  }}
  .row2 .cards .gcard{{ animation:fadeUp 0.4s cubic-bezier(0.16,1,0.3,1) both; }}
  .row2 .cards .gcard:nth-child(1){{ animation-delay:0.05s; }}
  .row2 .cards .gcard:nth-child(2){{ animation-delay:0.12s; }}
  .row2 .cards .gcard:nth-child(3){{ animation-delay:0.19s; }}
</style>
</head>
<body>

<!-- ── LIVE TICKER ─────────────────────────────────────────────────── -->
<div class="ticker-wrap">
  <span class="ticker-inner">{ticker_text}&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;{ticker_text}</span>
</div>

<!-- ── 3D HERO ──────────────────────────────────────────────────────── -->
<div id="outer">
  <div id="bg"><canvas id="particles"></canvas></div>
  <div id="ui">

    <!-- Header -->
    <div class="row1">
      <div class="ball-wrap"><canvas id="ball3d" width="62" height="62"></canvas></div>
      <div class="hero-title">
        <div class="pill"><span class="dot"></span> CRICDIT LIVE • INDIA NETWORK • 6-STACK AI</div>
        <h2>Live Match Prediction Dashboard</h2>
        <p>Real-time AI predictions from India cricket network • Auto-updates every 15 seconds</p>
        <div class="badges">
          <span class="badge lime">🏏 {n_matches} Live Match{'es' if n_matches != 1 else ''}</span>
          <span class="badge blue">⚡ CRR {crr:.2f}</span>
          <span class="badge">📈 Proj {proj} runs</span>
        </div>
      </div>
      <div class="gauge-wrap">
        <div class="gauge-title">AI Win %</div>
        <canvas id="gauge" width="118" height="72"></canvas>
      </div>
    </div>

    <!-- Cards + Sparkline -->
    <div class="row2">
      <div class="cards" id="cards"></div>
      <div class="spark-wrap">
        <div class="spark-title">Score Trend</div>
        <div class="spark-val" id="sparkVal">{runs}</div>
        <div class="spark-sub">runs (top match)</div>
        <canvas id="spark" width="148" height="90" style="margin-top:4px;"></canvas>
        <div class="spark-sub" style="margin-top:3px;">proj: <b style="color:#55A6FF">{proj}</b></div>
      </div>
    </div>

    <!-- Fan Pulse -->
    <div class="fan-bar">
      <div class="fan-label"><b>Fan Pulse</b> — React to live predictions</div>
      <div style="display:flex;gap:8px;">
        <button class="fbtn g" onclick="burst(event,'❤️','lc')">❤️ <span id="lc">128</span></button>
        <button class="fbtn o" onclick="burst(event,'🏏','sc')">🏏 <span id="sc">64</span></button>
        <button class="fbtn b" onclick="burst(event,'⚡','ac')">⚡ <span id="ac">92</span></button>
      </div>
    </div>

  </div>
</div>

<script>
const MATCHES = {cards_json};
const P_WIN   = {p_win:.1f};
const RUNS    = {runs};
const PROJ    = {proj};
const CRR     = {crr:.2f};

// ─── Particle Field ────────────────────────────────────────────────────────
(function(){{
  const c   = document.getElementById('particles');
  const ctx = c.getContext('2d');
  let W, H, pts=[];
  function resize(){{
    const outer = document.getElementById('outer');
    W = c.width  = outer.clientWidth;
    H = c.height = outer.clientHeight;
  }}
  resize();
  for(let i=0;i<110;i++) pts.push({{
    x:Math.random()*W, y:Math.random()*H,
    vx:(Math.random()-0.5)*0.26, vy:(Math.random()-0.5)*0.26,
    r:Math.random()*1.7+0.3, a:Math.random(),
    hue: Math.random()<0.6 ? '#B6F45C' : (Math.random()<0.5 ? '#55A6FF' : '#A78BFA')
  }});
  function draw(){{
    ctx.clearRect(0,0,W,H);
    ctx.fillStyle='rgba(9,10,12,0.78)';
    ctx.fillRect(0,0,W,H);
    for(let p of pts){{
      ctx.globalAlpha=p.a*0.6;
      ctx.fillStyle=p.hue;
      ctx.beginPath(); ctx.arc(p.x,p.y,p.r,0,Math.PI*2); ctx.fill();
      p.x+=p.vx; p.y+=p.vy;
      if(p.x<0||p.x>W) p.vx*=-1;
      if(p.y<0||p.y>H) p.vy*=-1;
    }}
    ctx.globalAlpha=1;
    for(let i=0;i<pts.length;i++){{
      for(let j=i+1;j<pts.length;j++){{
        const dx=pts[i].x-pts[j].x, dy=pts[i].y-pts[j].y;
        const d=Math.sqrt(dx*dx+dy*dy);
        if(d<75){{
          ctx.strokeStyle=`rgba(182,244,92,${{(1-d/75)*0.1}})`;
          ctx.lineWidth=0.5;
          ctx.beginPath(); ctx.moveTo(pts[i].x,pts[i].y); ctx.lineTo(pts[j].x,pts[j].y); ctx.stroke();
        }}
      }}
    }}
    requestAnimationFrame(draw);
  }}
  draw();
}})();

// ─── 3D Rotating Cricket Ball ──────────────────────────────────────────────
(function(){{
  const c   = document.getElementById('ball3d');
  const ctx = c.getContext('2d');
  let angle = 0;
  function draw(){{
    ctx.clearRect(0,0,62,62);
    const cx=31,cy=31,r=26;
    // Ground shadow
    const shad=ctx.createRadialGradient(cx+5,cy+5,2,cx+5,cy+5,r);
    shad.addColorStop(0,'rgba(0,0,0,0.5)'); shad.addColorStop(1,'rgba(0,0,0,0)');
    ctx.save(); ctx.scale(1,0.35); ctx.translate(0,30);
    ctx.fillStyle=shad; ctx.beginPath(); ctx.arc(cx,cy,r,0,Math.PI*2); ctx.fill();
    ctx.restore();
    // Ball body
    const bg=ctx.createRadialGradient(cx-10,cy-10,2,cx,cy,r);
    bg.addColorStop(0,'#FF6B4A'); bg.addColorStop(0.4,'#E0401A'); bg.addColorStop(1,'#8B1A05');
    ctx.fillStyle=bg; ctx.beginPath(); ctx.arc(cx,cy,r,0,Math.PI*2); ctx.fill();
    // Specular
    const spec=ctx.createRadialGradient(cx-10,cy-10,0,cx-10,cy-10,14);
    spec.addColorStop(0,'rgba(255,255,255,0.42)'); spec.addColorStop(1,'rgba(255,255,255,0)');
    ctx.fillStyle=spec; ctx.beginPath(); ctx.arc(cx,cy,r,0,Math.PI*2); ctx.fill();
    // Spinning seam
    ctx.save(); ctx.translate(cx,cy); ctx.rotate(angle);
    ctx.strokeStyle='rgba(255,255,255,0.75)'; ctx.lineWidth=1.4; ctx.setLineDash([2,2]);
    ctx.beginPath(); ctx.arc(0,0,r-2,-Math.PI/2,Math.PI/2); ctx.stroke();
    ctx.beginPath(); ctx.arc(0,0,r-2,Math.PI/2,Math.PI*1.5); ctx.stroke();
    ctx.restore();
    angle += 0.028;
    requestAnimationFrame(draw);
  }}
  draw();
}})();

// ─── Animated Gauge Arc ────────────────────────────────────────────────────
(function(){{
  const c   = document.getElementById('gauge');
  const ctx = c.getContext('2d');
  let curr=0, phase=0;
  function draw(){{
    curr += (P_WIN-curr)*0.05; phase+=0.07;
    ctx.clearRect(0,0,118,72);
    const cx=59, cy=62, r=48;
    // Track
    ctx.lineWidth=9; ctx.lineCap='round'; ctx.strokeStyle='rgba(255,255,255,0.08)';
    ctx.beginPath(); ctx.arc(cx,cy,r,Math.PI,2*Math.PI); ctx.stroke();
    // Fill
    const grad=ctx.createLinearGradient(cx-r,cy,cx+r,cy);
    grad.addColorStop(0,'#55A6FF'); grad.addColorStop(0.6,'#B6F45C'); grad.addColorStop(1,'#B6F45C');
    ctx.strokeStyle=grad;
    ctx.beginPath(); ctx.arc(cx,cy,r,Math.PI,Math.PI+curr/100*Math.PI); ctx.stroke();
    // Glow tip
    const tipA=Math.PI+curr/100*Math.PI;
    const tx=cx+Math.cos(tipA)*r, ty=cy+Math.sin(tipA)*r;
    const glow=ctx.createRadialGradient(tx,ty,0,tx,ty,9);
    glow.addColorStop(0,`rgba(182,244,92,${{0.6+0.2*Math.sin(phase)}})`);
    glow.addColorStop(1,'rgba(182,244,92,0)');
    ctx.fillStyle=glow; ctx.beginPath(); ctx.arc(tx,ty,9,0,Math.PI*2); ctx.fill();
    // Label
    ctx.fillStyle='#F5F5F5'; ctx.font='bold 17px Inter,sans-serif'; ctx.textAlign='center';
    ctx.fillText(curr.toFixed(0)+'%',cx,cy-8);
    ctx.fillStyle='#A1A1AA'; ctx.font='8px Inter,sans-serif';
    ctx.fillText('AI WIN PROB',cx,cy+2);
    requestAnimationFrame(draw);
  }}
  draw();
}})();

// ─── Score Sparkline ───────────────────────────────────────────────────────
(function(){{
  const c   = document.getElementById('spark');
  const ctx = c.getContext('2d');
  const W=148, H=90;
  // Generate synthetic over-by-over trajectory toward RUNS
  const pts=[];
  const n=20;
  for(let i=0;i<=n;i++) pts.push(Math.round(RUNS*(i/n)*(0.9+0.1*Math.random())));
  pts[n]=RUNS;
  let prog=0;
  function draw(){{
    prog=Math.min(prog+0.015,1);
    ctx.clearRect(0,0,W,H);
    const count=Math.max(2,Math.round(prog*(pts.length-1)));
    const slice=pts.slice(0,count+1);
    const mx=Math.max(...slice,PROJ,1);
    const sx=i=>6+i*(W-12)/(n);
    const sy=v=>H-6-(v/mx)*(H-14);
    // Projected line (dashed)
    if(PROJ>0){{
      ctx.save(); ctx.setLineDash([3,4]);
      ctx.strokeStyle='rgba(85,166,255,0.4)'; ctx.lineWidth=1.2;
      ctx.beginPath(); ctx.moveTo(sx(0),sy(PROJ)); ctx.lineTo(sx(n),sy(PROJ)); ctx.stroke();
      ctx.restore();
    }}
    // Fill area
    const grad=ctx.createLinearGradient(0,0,0,H);
    grad.addColorStop(0,'rgba(182,244,92,0.3)');
    grad.addColorStop(1,'rgba(182,244,92,0)');
    ctx.beginPath(); ctx.moveTo(sx(0),H);
    slice.forEach((v,i)=>ctx.lineTo(sx(i),sy(v)));
    ctx.lineTo(sx(slice.length-1),H); ctx.closePath();
    ctx.fillStyle=grad; ctx.fill();
    // Line
    ctx.strokeStyle='#B6F45C'; ctx.lineWidth=2; ctx.lineJoin='round'; ctx.lineCap='round';
    ctx.setLineDash([]);
    ctx.beginPath(); slice.forEach((v,i)=>i===0?ctx.moveTo(sx(0),sy(v)):ctx.lineTo(sx(i),sy(v)));
    ctx.stroke();
    // Dot at end
    const lv=slice[slice.length-1], li=slice.length-1;
    ctx.fillStyle='#B6F45C'; ctx.beginPath(); ctx.arc(sx(li),sy(lv),3.5,0,Math.PI*2); ctx.fill();
    if(prog<1) requestAnimationFrame(draw);
  }}
  draw();
}})();

// ─── 3D Glassmorphism Match Cards ─────────────────────────────────────────
(function(){{
  const container = document.getElementById('cards');
  const palette   = ['#55A6FF','#B6F45C','#FF914D'];
  MATCHES.forEach((m,i)=>{{
    const d=document.createElement('div');
    d.className='gcard'+(i===0?' active':'');
    d.innerHTML=`
      <div class="gc-match">${{m.fmt}} • ${{m.match}}</div>
      <div class="gc-score">${{m.bat}} ${{m.runs}}/${{m.wkts}}</div>
      <div class="gc-overs">${{m.overs}} ov • CRR ${{m.crr.toFixed(2)}}</div>
      <div class="gc-bar-wrap"><div class="gc-bar" id="bar${{i}}" style="width:0%;background:linear-gradient(90deg,${{palette[i]}},#B6F45C);"></div></div>
      <div class="gc-label"><span>Bat ${{m.pwin.toFixed(1)}}%</span><span>Bowl ${{(100-m.pwin).toFixed(1)}}%</span></div>
      <div class="gc-verdict">⚡ ${{m.verdict}}</div>
      <div class="gc-proj">Proj: <b style="color:#55A6FF">${{m.proj}}</b> runs</div>
    `;
    // 3D tilt
    d.addEventListener('mousemove',e=>{{
      const r=d.getBoundingClientRect();
      const rx=((e.clientY-r.top)/r.height-0.5)*-14;
      const ry=((e.clientX-r.left)/r.width-0.5)*14;
      d.style.transform=`perspective(500px) rotateX(${{rx}}deg) rotateY(${{ry}}deg) translateY(-3px)`;
      d.style.boxShadow=`inset 0 1px 0 rgba(255,255,255,0.12),0 16px 36px rgba(0,0,0,0.6),0 0 20px 2px rgba(182,244,92,0.09)`;
    }});
    d.addEventListener('mouseleave',()=>{{ d.style.transform=''; d.style.boxShadow=''; }});
    container.appendChild(d);
    setTimeout(()=>{{ document.getElementById('bar'+i).style.width=m.pwin+'%'; }}, 220+i*130);
  }});
}})();

// ─── Fan Pulse reactions ───────────────────────────────────────────────────
function burst(e,emoji,id){{
  const el=document.getElementById(id);
  el.textContent=parseInt(el.textContent,10)+1;
  for(let i=0;i<8;i++){{
    const p=document.createElement('span');
    p.className='particle'; p.textContent=emoji;
    p.style.left=(e.clientX+(Math.random()-0.5)*54)+'px';
    p.style.top=(e.clientY-10)+'px';
    document.body.appendChild(p);
    setTimeout(()=>p.remove(),1100);
  }}
}}
</script>
</body>
</html>"""

    components.html(html, height=680)
