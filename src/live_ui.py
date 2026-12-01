"""Reusable mid-screen Live Matches & 6-Stack AI Predictions UI with live-updating charts."""
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src import live as lv
from src import live_feed as lf
from src import ui
from src.config import COL


@st.cache_resource(show_spinner=False)
def _live_bundle():
    return lv.get_live()


def _day_by_day_chart(height=250, title="Day-by-Day Live Match Score Updates"):
    """Build a Plotly chart from persisted day-by-day live score history."""
    hist = lf.load_live_history()
    fig = go.Figure()
    if hist.empty or "runs" not in hist.columns:
        fig.add_annotation(text="Collecting live score updates...", showarrow=False, font=dict(color=COL["muted"]))
        return ui.style(fig, height=height, title=title, legend=False)

    hist["label"] = hist["date"].astype(str) + " " + hist["time_ist"].astype(str)
    for m_name, grp in hist.groupby("match", sort=False):
        grp = grp.tail(40)
        fig.add_scatter(
            x=grp["label"],
            y=grp["runs"],
            mode="lines+markers",
            name=m_name,
            text=[f"{r['batting_team']} {r['runs']}/{r['wickets']} ({r['overs']} ov, CRR {r['crr']})"
                  for _, r in grp.iterrows()],
            hoverinfo="text+name",
        )
    fig.update_xaxes(title="Date & Time (IST)")
    fig.update_yaxes(title="Runs scored")
    return ui.style(fig, height=height, title=title)


def _stack_specific_chart(stack_num, active_rows, height=250):
    """Build a live-updating chart tailored to the specific tech tab."""
    fig = go.Figure()
    if not active_rows:
        fig.add_annotation(text="Waiting for active live matches...", showarrow=False, font=dict(color=COL["muted"]))
        return ui.style(fig, height=height, title=f"Stack {stack_num} Live Chart", legend=False)

    names = [r["match"] for r in active_rows]

    if stack_num == 1:
        crrs = [r["crr"] or 0.0 for r in active_rows]
        rrrs = [r["rrr"] or 0.0 for r in active_rows]
        fig.add_bar(x=names, y=crrs, name="Current RR (CRR)", marker_color=COL["lime"],
                    text=[f"{v:.2f}" for v in crrs], textposition="outside")
        if any(v > 0 for v in rrrs):
            fig.add_bar(x=names, y=rrrs, name="Required RR (RRR)", marker_color=COL["orange"],
                        text=[f"{v:.2f}" if v > 0 else "" for v in rrrs], textposition="outside")
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Run Rate (RPO)", range=[0, max(crrs + rrrs + [10]) * 1.25])
        return ui.style(fig, height=height, title="Live Run Rate (CRR vs RRR)")

    if stack_num == 2:
        zs = [r["z_score_val"] if r["z_score_val"] is not None else 0.0 for r in active_rows]
        colors = [COL["lime"] if z >= 0 else COL["orange"] for z in zs]
        fig.add_bar(x=names, y=zs, marker_color=colors,
                    text=[f"{z:+.2f}σ" for z in zs], textposition="outside")
        fig.add_hline(y=0, line_dash="dash", line_color=COL["muted"])
        fig.update_yaxes(title="Z-Score vs Par (σ)", range=[min(zs + [-1.5]) - 0.5, max(zs + [1.5]) + 0.6])
        return ui.style(fig, height=height, title="Live Run-Rate Z-Score vs IPL Par")

    if stack_num == 3:
        p_pois = [100 * (r["p_pois_val"] or 0.0) for r in active_rows]
        p_ml = [100 * (r["p_bat"] or 0.0) for r in active_rows]
        fig.add_bar(x=names, y=p_pois, name="Poisson / Par %", marker_color=COL["blue"],
                    text=[f"{v:.1f}%" for v in p_pois], textposition="outside")
        fig.add_bar(x=names, y=p_ml, name="ML Win %", marker_color=COL["lime"],
                    text=[f"{v:.1f}%" for v in p_ml], textposition="outside")
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Probability (%)", range=[0, 115])
        return ui.style(fig, height=height, title="Live Poisson vs ML Win Probability")

    if stack_num == 4:
        dp_r = [100 * (r["dp_run_val"] or 0.0) for r in active_rows]
        dp_w = [100 * (r["dp_wkt_val"] or 0.0) for r in active_rows]
        fig.add_bar(x=names, y=dp_r, name="+6 Runs Impact (ΔP)", marker_color=COL["lime"],
                    text=[f"{v:+.1f}%" for v in dp_r], textposition="outside")
        fig.add_bar(x=names, y=dp_w, name="+1 Wicket Impact (ΔP)", marker_color=COL["orange"],
                    text=[f"{v:+.1f}%" for v in dp_w], textposition="outside")
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Win % Change (ΔP)")
        return ui.style(fig, height=height, title="Live Calculus Gradients (dP/d6 & dP/dWkt)")

    if stack_num == 5:
        curr = [r["runs"] or 0 for r in active_rows]
        proj = [r["reg_proj_val"] or r["projected_score"] or (r["runs"] or 0) for r in active_rows]
        fig.add_bar(x=names, y=curr, name="Current Score", marker_color=COL["blue"],
                    text=[str(v) for v in curr], textposition="outside")
        fig.add_bar(x=names, y=proj, name="Regression Projected Final", marker_color=COL["lime"],
                    text=[str(v) for v in proj], textposition="outside")
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Runs", range=[0, max(proj + curr + [150]) * 1.2])
        return ui.style(fig, height=height, title="Live Current vs Regression Projected Score")

    # Stacks 6, 7, 8, 9: Live ML Win Probability
    bat_p = [100 * (r["p_bat"] or 0.0) for r in active_rows]
    bowl_p = [100 * (r["p_bowl"] or 0.0) for r in active_rows]
    fig.add_bar(x=names, y=bat_p, name="Batting Win %", marker_color=COL["lime"],
                text=[f"{v:.1f}%" for v in bat_p], textposition="outside")
    fig.add_bar(x=names, y=bowl_p, name="Bowling Win %", marker_color=COL["blue"],
                text=[f"{v:.1f}%" for v in bowl_p], textposition="outside")
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="Win Probability (%)", range=[0, 115])
    return ui.style(fig, height=height, title="Live AI Win Probability (%)")


def _animated_live_web_dashboard_html(sel_row):
    """Render broadcast-style animated count-up readings + animated real-data Canvas charts."""
    hist = lf.load_live_history()
    match_name = sel_row.get("match", "Live Match")
    bat_team = sel_row.get("batting_team") or "BAT"
    runs = int(sel_row.get("runs") or 0)
    wkts = int(sel_row.get("wickets") or 0)
    overs = str(sel_row.get("overs") or "0.0")
    crr = float(sel_row.get("crr") or 0.0)
    proj = int(sel_row.get("reg_proj_val") or sel_row.get("projected_score") or runs)
    p_win = float(sel_row.get("p_bat") if sel_row.get("p_bat") is not None else 0.5) * 100.0

    # Extract real match history points for this match (or fallback to current point)
    pts_runs, pts_prob, pts_lbl = [], [], []
    if not hist.empty and "match" in hist.columns:
        sub = hist[hist["match"] == match_name].tail(30)
        if not sub.empty:
            pts_runs = [int(x) for x in sub["runs"].fillna(0).tolist()]
            pts_prob = [round(float(x) * 100.0, 1) if pd.notna(x) else 50.0 for x in sub["p_bat"].tolist()]
            pts_lbl = [str(x) for x in sub["overs"].fillna("").tolist()]
    if not pts_runs:
        pts_runs = [max(0, runs - 12), max(0, runs - 5), runs]
        pts_prob = [50.0, round(p_win * 0.96, 1), round(p_win, 1)]
        pts_lbl = ["prev", "prev", overs]

    return f"""
    <!DOCTYPE html>
    <html><head><style>
      * {{ box-sizing: border-box; font-family: 'Inter', system-ui, sans-serif; }}
      body {{ margin: 0; background: transparent; color: #F5F5F5; overflow: hidden; }}
      .wrap {{
        background: linear-gradient(145deg, #10131b, #171c28);
        border: 1px solid rgba(182, 244, 92, 0.25);
        border-radius: 14px; padding: 14px 16px;
      }}
      .top {{
        display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 12px;
      }}
      .kpi {{
        background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.07);
        border-radius: 10px; padding: 10px 12px; font-variant-numeric: tabular-nums;
      }}
      .kpi-lbl {{ font-size: 11px; color: #A1A1AA; text-transform: uppercase; letter-spacing: 0.05em; }}
      .kpi-val {{ font-size: 22px; font-weight: 800; color: #B6F45C; margin-top: 2px; }}
      .kpi-sub {{ font-size: 11px; color: #D4D4D8; margin-top: 2px; }}
      .charts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
      .cbox {{
        background: rgba(9, 10, 12, 0.55); border: 1px solid rgba(255,255,255,0.07);
        border-radius: 10px; padding: 10px 12px;
      }}
      .ctitle {{ font-size: 12px; font-weight: 600; color: #E4E4E7; margin-bottom: 6px; }}
      canvas {{ width: 100%; height: 145px; display: block; }}
    </style></head>
    <body>
      <div class="wrap">
        <div class="top">
          <div class="kpi">
            <div class="kpi-lbl">{match_name} • Live Score</div>
            <div class="kpi-val"><span id="kRuns">0</span>/{wkts}</div>
            <div class="kpi-sub">{bat_team} • {overs} overs</div>
          </div>
          <div class="kpi">
            <div class="kpi-lbl">Current Run Rate</div>
            <div class="kpi-val" style="color:#55A6FF;" id="kCrr">0.00</div>
            <div class="kpi-sub">Runs per over (live)</div>
          </div>
          <div class="kpi">
            <div class="kpi-lbl">Projected Score</div>
            <div class="kpi-val" style="color:#FF914D;" id="kProj">0</div>
            <div class="kpi-sub">Wicket-adjusted OLS</div>
          </div>
          <div class="kpi">
            <div class="kpi-lbl">AI Win Probability</div>
            <div class="kpi-val" id="kWin">0.0%</div>
            <div class="kpi-sub">{bat_team} live win chance</div>
          </div>
        </div>
        <div class="charts">
          <div class="cbox">
            <div class="ctitle">Animated Live Score Progression ({match_name})</div>
            <canvas id="scoreCanvas" width="460" height="145"></canvas>
          </div>
          <div class="cbox">
            <div class="ctitle">Animated Live AI Win % Curve</div>
            <canvas id="winCanvas" width="460" height="145"></canvas>
          </div>
        </div>
      </div>
      <script>
        const targetRuns = {runs};
        const targetCrr = {crr:.2f};
        const targetProj = {proj};
        const targetWin = {p_win:.1f};
        const ptsRuns = {json.dumps(pts_runs)};
        const ptsProb = {json.dumps(pts_prob)};

        // Count-up animated readings
        const startT = performance.now();
        const dur = 850;
        function tickReadings(now) {{
          const t = Math.min(1, (now - startT) / dur);
          const ease = 1 - Math.pow(1 - t, 3);
          document.getElementById('kRuns').textContent = Math.round(targetRuns * ease);
          document.getElementById('kCrr').textContent = (targetCrr * ease).toFixed(2);
          document.getElementById('kProj').textContent = Math.round(targetProj * ease);
          document.getElementById('kWin').textContent = (targetWin * ease).toFixed(1) + '%';
          if (t < 1) requestAnimationFrame(tickReadings);
        }}
        requestAnimationFrame(tickReadings);

        // Animated progressive line renderer
        function animateLine(canvasId, data, color, minY, maxY, showMid50) {{
          const c = document.getElementById(canvasId);
          const ctx = c.getContext('2d');
          const W = c.width, H = c.height;
          const padL = 34, padR = 16, padT = 14, padB = 18;
          let prog = 0;
          let pulse = 0;

          function draw() {{
            prog = Math.min(1, prog + 0.035);
            pulse += 0.08;
            ctx.clearRect(0, 0, W, H);

            // Grid
            ctx.strokeStyle = 'rgba(255,255,255,0.07)';
            ctx.lineWidth = 1;
            for (let g = 0; g <= 2; g++) {{
              const gy = padT + (H - padT - padB) * (g / 2);
              ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(W - padR, gy); ctx.stroke();
            }}
            if (showMid50) {{
              const y50 = padT + (H - padT - padB) * 0.5;
              ctx.setLineDash([4, 4]);
              ctx.strokeStyle = 'rgba(161,161,170,0.45)';
              ctx.beginPath(); ctx.moveTo(padL, y50); ctx.lineTo(W - padR, y50); ctx.stroke();
              ctx.setLineDash([]);
            }}

            // Y labels
            ctx.fillStyle = '#A1A1AA'; ctx.font = '10px Inter, sans-serif';
            ctx.fillText(Math.round(maxY), 4, padT + 4);
            ctx.fillText(Math.round(minY), 4, H - padB);

            const n = data.length;
            const lo = minY, hi = Math.max(maxY, lo + 1);
            const coords = data.map((v, i) => {{
              const x = padL + (n === 1 ? 0.5 : i / (n - 1)) * (W - padL - padR);
              const y = padT + (1 - (v - lo) / (hi - lo)) * (H - padT - padB);
              return [x, y];
            }});

            const maxIdx = Math.max(1, Math.floor(prog * (coords.length - 1)));
            ctx.strokeStyle = color; ctx.lineWidth = 2.5;
            ctx.beginPath();
            for (let i = 0; i <= maxIdx; i++) {{
              if (i === 0) ctx.moveTo(coords[i][0], coords[i][1]);
              else ctx.lineTo(coords[i][0], coords[i][1]);
            }}
            ctx.stroke();

            // Pulsing live dot at current tip
            const tip = coords[maxIdx];
            ctx.fillStyle = color;
            ctx.globalAlpha = 0.25 + 0.15 * Math.sin(pulse);
            ctx.beginPath(); ctx.arc(tip[0], tip[1], 8 + 2 * Math.sin(pulse), 0, Math.PI * 2); ctx.fill();
            ctx.globalAlpha = 1;
            ctx.beginPath(); ctx.arc(tip[0], tip[1], 4, 0, Math.PI * 2); ctx.fill();

            requestAnimationFrame(draw);
          }}
          draw();
        }}

        const rMin = Math.max(0, Math.min(...ptsRuns) - 10);
        const rMax = Math.max(...ptsRuns) + 12;
        animateLine('scoreCanvas', ptsRuns, '#55A6FF', rMin, rMax, false);
        animateLine('winCanvas', ptsProb, '#B6F45C', 0, 100, true);
      </script>
    </body></html>
    """


def _render_live_body(key_prefix="home", show_detail=True):
    cfg = lf.load_live_config()
    df, rows, ts_ist, err = lf.fetch_live_matches(_live_bundle())

    st.caption(
        f"Connected: **{cfg['network']}** • Feed: `{cfg['rss_url']}` • "
        f"Updated: **{ts_ist}** • Auto-saved to `data/processed/live_snapshot.csv` & `live_history.csv`"
    )
    if err:
        st.warning(err)
        return None
    if df.empty:
        st.info("No live matches found on the feed right now. Waiting for next update...")
        return None

    # Mid-screen 6-stack live matches predictions table
    st.dataframe(df, hide_index=True, width="stretch")

    active_rows = [r for r in rows if r["runs"] is not None]
    if not show_detail or not active_rows:
        return rows

    labels = [f"{r['match']} — {r['batting_team']} {r['runs']}/{r['wickets']} ({r['overs']} ov)" for r in active_rows]
    sel_idx = st.selectbox(
        "Inspect live match across all 6 AI & statistical stacks",
        range(len(active_rows)),
        format_func=lambda i: labels[i],
        key=f"{key_prefix}_live_sel",
    )
    sel = active_rows[sel_idx]

    components.html(_animated_live_web_dashboard_html(sel), height=305)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Score", f"{sel['batting_team']} {sel['runs']}/{sel['wickets']}", f"{sel['overs']} ov")
    c2.metric("Current Run Rate", f"{sel['crr']:.2f}" if sel["crr"] is not None else "—")
    c3.metric("Required Run Rate", f"{sel['rrr']:.2f}" if sel["rrr"] is not None else "—",
              f"Target {sel['target']}" if sel["target"] else "1st innings")
    c4.metric("Regression Proj. Score", sel["stack5_reg_score"])
    c5.metric(
        f"{sel['batting_team'] or 'Batting'} ML Win %",
        f"{sel['p_bat']:.1%}" if sel["p_bat"] is not None else "—",
        sel["pred_method"],
    )

    st.markdown("#### Live 6-Stack AI Predictions")
    s_df = pd.DataFrame([
        {"Stack": "1. Dashboard (Run-Rate Momentum)", "Live Prediction": sel["stack1_dashboard"]},
        {"Stack": "2. Statistics Lab (Par Z-Score)", "Live Prediction": sel["stack2_zscore"]},
        {"Stack": "3. Probability Lab (Poisson Chase)", "Live Prediction": sel["stack3_prob"]},
        {"Stack": "4. Calculus (dP/d6 & dP/dWicket)", "Live Prediction": sel["stack4_grad"]},
        {"Stack": "5. Regression (Wicket-Adj. Score)", "Live Prediction": sel["stack5_reg_score"]},
        {"Stack": "6. ML Ensemble (LR + GradBoost)", "Live Prediction": sel["stack6_ml_win"]},
    ])
    st.dataframe(s_df, hide_index=True, width="stretch")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if sel["p_bat"] is not None and sel["p_bowl"] is not None:
            bat_lbl = sel["batting_team"] or "Batting"
            bowl_lbl = sel["bowling_team"] or "Bowling"
            fig_wp = go.Figure(go.Bar(
                x=[sel["p_bat"], sel["p_bowl"]],
                y=[bat_lbl, bowl_lbl],
                orientation="h",
                marker_color=[COL["lime"], COL["blue"]],
                text=[f"{sel['p_bat']:.1%}", f"{sel['p_bowl']:.1%}"],
                textposition="inside",
            ))
            fig_wp.update_xaxes(range=[0, 1], title="Win Probability")
            st.plotly_chart(ui.style(fig_wp, height=230, title=f"Win Probability ({sel['match']})", legend=False), width="stretch")
        else:
            st.info(f"{sel['match']}: {sel['status_text']}")

    with col_b:
        rr_names = ["Current RR (CRR)"]
        rr_vals = [sel["crr"] or 0.0]
        rr_cols = [COL["lime"]]
        if sel["rrr"] is not None:
            rr_names.append("Required RR (RRR)")
            rr_vals.append(sel["rrr"])
            rr_cols.append(COL["orange"])
        if sel["projected_score"] is not None and sel["ball_limit"]:
            par_rr = (sel["target"] / (sel["ball_limit"] / 6.0)) if sel["target"] else (168.0 / 20.0)
            rr_names.append("Target / Par RR")
            rr_vals.append(round(par_rr, 2))
            rr_cols.append(COL["blue"])

        fig_rr = go.Figure(go.Bar(
            x=rr_names,
            y=rr_vals,
            marker_color=rr_cols,
            text=[f"{v:.2f}" for v in rr_vals],
            textposition="outside",
        ))
        fig_rr.update_yaxes(title="Runs per over", range=[0, max(rr_vals + [10]) * 1.25])
        st.plotly_chart(ui.style(fig_rr, height=230, title="Real-Time Run Rate", legend=False), width="stretch")

    with col_c:
        st.plotly_chart(_day_by_day_chart(height=230, title="Day-by-Day Score Updates"), width="stretch")

    return rows


@st.fragment(run_every=15)
def _auto_live_fragment(key_prefix="home", show_detail=True):
    _render_live_body(key_prefix=key_prefix, show_detail=show_detail)


def render_live_panel(key_prefix="home", show_detail=True):
    """Render the mid-screen live matches & 6-stack AI predictions panel."""
    cfg = lf.load_live_config()
    h1, h2, h3 = st.columns([5.5, 2.5, 1.5])
    h1.markdown("### Live Matches & 6-Stack AI Predictions")
    auto_on = h2.toggle(
        f"Live auto-update ({cfg['auto_refresh_seconds']}s)",
        value=cfg.get("enabled", True),
        key=f"{key_prefix}_auto",
    )
    if auto_on != cfg.get("enabled", True):
        cfg["enabled"] = auto_on
        lf.save_live_config(cfg)

    if h3.button("Refresh now", key=f"{key_prefix}_refresh"):
        st.rerun()

    if auto_on:
        _auto_live_fragment(key_prefix=key_prefix, show_detail=show_detail)
    else:
        _render_live_body(key_prefix=key_prefix, show_detail=show_detail)

    with st.expander("Saved Live Link & Deploy Persistence"):
        st.markdown(
            f"- **Live Feed Status:** `{'ENABLED' if cfg.get('enabled', True) else 'PAUSED'}` (saved in `data/live_config.json` — stays enabled on deploy/restart)\n"
            f"- **Live RSS Link:** `{cfg['rss_url']}`\n"
            f"- **Live Match JSON Template:** `{cfg['match_json_url']}`\n"
            f"- **Day-by-Day Live History:** `data/processed/live_history.csv`\n"
            f"- **Auto-Saved Snapshot:** `data/processed/live_snapshot.csv` & `data/processed/live_snapshot.json`"
        )


def _plain_verdict(r):
    """Human-friendly one-liner for non-technical viewers."""
    m = r.get("match", "Match")
    p = r.get("p_bat")
    bat = r.get("batting_team") or "Batting side"
    bowl = r.get("bowling_team") or "Bowling side"
    crr = r.get("crr")
    if p is None:
        return f"🏏 <b>{m}</b>: {r.get('status_text', 'Match in progress')}"
    if p >= 0.99:
        return f"🏆 <b>{m}</b>: {bat} is in a winning position ({p:.0%})"
    if p <= 0.01:
        return f"🛡️ <b>{m}</b>: {bowl} is in a winning position ({1 - p:.0%})"
    leader = bat if p >= 0.5 else bowl
    pct = max(p, 1 - p)
    pace = f"scoring at {crr:.1f} runs/over" if crr else "in action"
    return f"⚡ <b>{m}</b> ({pace}): <b>{leader}</b> favored to win (<b>{pct:.0%}</b>)"


def _animated_match_cards_html(active_rows):
    """Render animated HTML5/CSS win-probability progress bars for all active matches."""
    cards_html = []
    for r in active_rows[:3]:
        p = r.get("p_bat")
        pct_num = round(100 * p, 1) if p is not None else 50.0
        has_prob = p is not None
        bat = r.get("batting_team") or "Bat"
        bowl = r.get("bowling_team") or "Bowl"
        verdict = _plain_verdict(r)
        bar_width = pct_num if has_prob else 50
        prob_label = f"{bat} {pct_num:.1f}% vs {bowl} {100 - pct_num:.1f}%" if has_prob else "Test / Multi-day in progress"
        cards_html.append(f"""
        <div class="mcard">
          <div class="verdict">{verdict}</div>
          <div class="bar-wrap"><div class="bar-fill" data-w="{bar_width}"></div></div>
          <div class="bar-lbl">{prob_label}</div>
        </div>
        """)
    return f"""
    <!DOCTYPE html>
    <html><head><style>
      * {{ box-sizing: border-box; font-family: 'Inter', system-ui, sans-serif; }}
      body {{ margin: 0; background: transparent; color: #F5F5F5; overflow: hidden; }}
      .row {{ display: grid; grid-template-columns: repeat({min(len(active_rows), 3)}, 1fr); gap: 10px; }}
      .mcard {{
        background: linear-gradient(150deg, #151821, #1b202b);
        border: 1px solid rgba(255,255,255,0.09); border-radius: 12px; padding: 10px 12px;
        animation: popIn 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
      }}
      @keyframes popIn {{
        from {{ opacity: 0; transform: translateY(8px); }}
        to {{ opacity: 1; transform: translateY(0); }}
      }}
      .verdict {{ font-size: 12px; color: #E4E4E7; margin-bottom: 8px; line-height: 1.35; }}
      .bar-wrap {{
        width: 100%; height: 9px; background: #262A33; border-radius: 99px; overflow: hidden;
      }}
      .bar-fill {{
        height: 100%; width: 0%; border-radius: 99px;
        background: linear-gradient(90deg, #55A6FF, #B6F45C);
        transition: width 1.1s cubic-bezier(0.16, 1, 0.3, 1);
      }}
      .bar-lbl {{ font-size: 11px; color: #A1A1AA; margin-top: 5px; font-variant-numeric: tabular-nums; }}
    </style></head>
    <body>
      <div class="row">{''.join(cards_html)}</div>
      <script>
        requestAnimationFrame(() => {{
          document.querySelectorAll('.bar-fill').forEach(el => {{
            el.style.width = el.dataset.w + '%';
          }});
        }});
      </script>
    </body></html>
    """


@st.fragment(run_every=15)
def render_stack_live_banner(stack_num, stack_title, key_prefix):
    """Auto-updating live feed marks + animated win meters + live-updating charts for every tech tab."""
    cfg = lf.load_live_config()
    if not cfg.get("enabled", True):
        return
    df, rows, ts_ist, err = lf.fetch_live_matches(_live_bundle())
    if err or df.empty:
        return

    active = [r for r in rows if r["runs"] is not None]
    stack_col = {
        1: "stack1_dashboard",
        2: "stack2_zscore",
        3: "stack3_prob",
        4: "stack4_grad",
        5: "stack5_reg_score",
        6: "stack6_ml_win",
    }.get(stack_num, "stack6_ml_win")

    with st.expander(
        f"LIVE FEED MARKS & ANIMATED CHARTS ({ts_ist}) — Stack {stack_num}: {stack_title} | {len(active)} active matches",
        expanded=True,
    ):
        if active:
            components.html(_animated_live_web_dashboard_html(active[0]), height=305)
            components.html(_animated_match_cards_html(active), height=98)
            cols = st.columns(min(len(active), 3))
            for idx, r in enumerate(active[:3]):
                cols[idx].metric(
                    f"{r['match']} ({r['overs']} ov)",
                    f"{r['batting_team']} {r['runs']}/{r['wickets']}",
                    f"{r[stack_col]}",
                )
            c_left, c_right = st.columns(2)
            with c_left:
                st.plotly_chart(_stack_specific_chart(stack_num, active, height=250), width="stretch")
            with c_right:
                st.plotly_chart(_day_by_day_chart(height=250, title="Day-by-Day Live Score Updates"), width="stretch")

        st.dataframe(df, hide_index=True, width="stretch")


@st.fragment(run_every=15)
def render_live_scoreboard(key_prefix="live"):
    """Professional live scorecards and score/win charts; no banner or HTML animation."""
    cfg = lf.load_live_config()
    df, rows, ts_ist, err = lf.fetch_live_matches(_live_bundle())

    h1, h2 = st.columns([5, 2])
    h1.markdown("### Live Match Scoreboard")
    h2.caption(f"Updated {ts_ist}")

    if err:
        st.warning(err)
        return
    if not rows:
        st.info("No live matches are currently available from the feed.")
        return

    active = [r for r in rows if r.get("runs") is not None]
    if active:
        cols = st.columns(min(3, len(active)))
        for i, r in enumerate(active[:3]):
            team = r.get("batting_team") or r.get("match", "Live")
            score = f"{team} {r['runs']}/{r['wickets']}"
            detail = f"{r['overs']} ov"
            if r.get("target"):
                detail += f" • Target {r['target']}"
            cols[i].metric(score, detail, r.get("status_text", "Live")[:38])

    scoreboard = []
    for r in rows:
        score = "—"
        if r.get("runs") is not None:
            score = f"{r['runs']}/{r['wickets']}"
            if r.get("batting_team"):
                score = f"{r['batting_team']} {score}"
        scoreboard.append({
            "Match": r.get("match", ""),
            "Status": r.get("status_text", ""),
            "Format": r.get("format", ""),
            "Score": score,
            "Overs": r.get("overs") or "—",
            "CRR": round(r["crr"], 2) if r.get("crr") is not None else None,
            "RRR": round(r["rrr"], 2) if r.get("rrr") is not None else None,
            "Target": r.get("target") or None,
            "Win %": round(100 * r["p_bat"], 1) if r.get("p_bat") is not None else None,
        })
    st.dataframe(pd.DataFrame(scoreboard), hide_index=True, width="stretch", height=260)

    if active:
        names = [r["match"] for r in active]
        crr = [r["crr"] or 0 for r in active]
        rrr = [r["rrr"] or 0 for r in active]
        win = [100 * r["p_bat"] if r.get("p_bat") is not None else None for r in active]

        col1, col2 = st.columns(2)
        with col1:
            fig_rr = go.Figure()
            fig_rr.add_bar(x=names, y=crr, name="CRR", marker_color=COL["lime"], text=[f"{v:.2f}" for v in crr], textposition="outside")
            if any(rrr):
                fig_rr.add_bar(x=names, y=rrr, name="RRR", marker_color=COL["orange"], text=[f"{v:.2f}" if v else "" for v in rrr], textposition="outside")
            fig_rr.update_layout(barmode="group", legend=dict(orientation="h"))
            fig_rr.update_yaxes(title="Runs per over", rangemode="tozero")
            st.plotly_chart(ui.style(fig_rr, height=300, title="Live Run Rates"), width="stretch")
        with col2:
            fig_win = go.Figure()
            valid_names = [name for name, value in zip(names, win) if value is not None]
            valid_win = [value for value in win if value is not None]
            if valid_win:
                fig_win.add_bar(x=valid_names, y=valid_win, marker_color=COL["blue"], text=[f"{v:.1f}%" for v in valid_win], textposition="outside")
                fig_win.update_yaxes(title="Win probability (%)", range=[0, 100])
            else:
                fig_win.add_annotation(text="Win probability appears after a chase state is available", showarrow=False)
            st.plotly_chart(ui.style(fig_win, height=300, title="Live Win Probability"), width="stretch")
