"""
dashboard.py
============
ONE-PAGE DASHBOARD (PC / widescreen view)

WHAT THIS FILE DOES (plain English)
-----------------------------------
The normal app shows results as a long page you scroll through, with the RCA
content hidden in tabs. This file puts EVERYTHING on one wide dashboard:

  Row 0 : title bar, model badge, report download
  Row 1 : verdict (fault + action + priority), 4 KPI cards, confidence gauge
  Row 2 : waveform | mel-spectrogram | probability chart + top-3
  Row 3 : fishbone diagram | 5-Why chain
  Row 4 : possible failure modes | corrective action | 7 QC tools

It is called from app.py after the AI has made a prediction.
"""

import datetime
import streamlit as st
import matplotlib.pyplot as plt

from rca_knowledge import (RCA_DB, SEVEN_QC_TOOLS, SEVERITY_COLOR,
                           draw_fishbone, rca_report_text)

DASH_CSS = """
<style>
  .hero-block { display:none; }                          /* hide the big welcome banner */
  .block-container { padding-top: 1rem; padding-bottom: 1rem; }

  .dash-bar { display:flex; justify-content:space-between; align-items:center;
              background:linear-gradient(135deg,#0d2137,#1a2f4a); border:1px solid #1e3a5f;
              border-radius:12px; padding:10px 18px; }
  .dash-title { font-size:1.35rem; font-weight:800; color:#4facfe; margin:0; }
  .dash-meta  { color:#8b9dae; font-size:0.82rem; margin:2px 0 0 0; }
  .dash-h     { font-size:0.95rem; font-weight:700; color:#4facfe; margin:0 0 6px 0; }
  .badge      { display:inline-block; border-radius:12px; padding:2px 10px;
                font-size:0.74rem; font-weight:700; margin:2px 3px 2px 0; }
  .verdict    { border-radius:12px; padding:12px 16px; min-height:150px; }
  .kpi        { background:#0d1f33; border:1px solid #1e3a5f; border-radius:12px;
                padding:12px 8px; text-align:center; min-height:150px;
                display:flex; flex-direction:column; justify-content:center; }
  .kpi-v      { font-size:1.55rem; font-weight:800; margin:0; }
  .kpi-l      { font-size:0.78rem; color:#8b9dae; margin:4px 0 0 0; }
  .mini       { border-left:4px solid #4facfe; background:#0d1f33; border-radius:8px;
                padding:6px 10px; margin:5px 0; font-size:0.8rem; color:#c3d0dc; line-height:1.38; }
  .mini b     { color:#e8edf3; }
  .why-row    { display:flex; gap:8px; align-items:flex-start; margin:6px 0;
                font-size:0.83rem; color:#c3d0dc; line-height:1.35; }
  .why-n      { min-width:24px; height:24px; border-radius:50%; background:#1e3a5f; color:#4facfe;
                font-weight:700; text-align:center; line-height:24px; font-size:0.75rem; }
  .qc-row     { margin:6px 0; font-size:0.8rem; color:#c3d0dc; line-height:1.38; }
  .qc-row b   { color:#4facfe; }
</style>
"""


def _badge(text, color):
    return (f"<span class='badge' style='background:{color}22;color:{color};"
            f"border:1px solid {color}'>{text}</span>")


def _panel_title(text):
    st.markdown(f"<p class='dash-h'>{text}</p>", unsafe_allow_html=True)


def _report_text(ctx):
    """Plain-text report for the download button."""
    info, scores = ctx["top_info"], ctx["fault_scores"]
    lines = [
        "AUTOMOTIVE FAULT - RCA REPORT",
        "=" * 44,
        f"Date/Time : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"File      : {ctx['file_name']}",
        f"Model     : {ctx['model_label']}",
        "",
        "DIAGNOSIS",
        "---------",
        f"Fault detected : {info['status']}",
        f"Severity       : {ctx['severity']}",
        f"Confidence     : {ctx['top_conf'] * 100:.1f}%",
        f"Recommended    : {info['action']}",
        "",
        "FAULT PROBABILITIES",
        "-------------------",
    ]
    for f, s in sorted(scores.items(), key=lambda x: -x[1]):
        lines.append(f"  {f.replace('_', ' ').title():22s} {s * 100:5.1f}%")
    lines += ["", rca_report_text(ctx["top_fault"]), "", "=" * 44, "END OF REPORT"]
    return "\n".join(lines)


def render_dashboard(ctx):
    """Draw the whole one-page dashboard. `ctx` is a dict prepared by app.py."""
    fault, conf = ctx["top_fault"], ctx["top_conf"]
    info, sev = ctx["top_info"], ctx["severity"]
    scores = ctx["fault_scores"]
    fault_info = ctx["FAULT_INFO"]
    db = RCA_DB[fault]
    title = db["title"]
    sev_color = {"NONE": "#2ecc71", "MEDIUM": "#f39c12", "HIGH": "#e74c3c"}.get(sev, "#4facfe")
    standin = ctx["model_label"].startswith("OFFLINE")
    ranked = sorted(scores.items(), key=lambda x: -x[1])

    st.markdown(DASH_CSS, unsafe_allow_html=True)
    try:
        root = st.container(key="rca_dashboard")     # key lets us find it for a snapshot
    except TypeError:                                # older Streamlit versions
        root = st.container()

    with root:
        # ───────────────────────── Row 0: title bar ─────────────────────────
        h1, h2 = st.columns([5, 1.2])
        with h1:
            now = datetime.datetime.now().strftime("%d %b %Y, %H:%M")
            badge = _badge("Model: " + ctx["model_label"], "#f39c12" if standin else "#2ecc71")
            st.markdown(
                f"<div class='dash-bar'><div><p class='dash-title'>🚗 AutoFault RCA Dashboard</p>"
                f"<p class='dash-meta'>File: {ctx['file_name']} &nbsp;|&nbsp; {now}</p></div>"
                f"<div>{badge}</div></div>", unsafe_allow_html=True)
        with h2:
            st.download_button("⬇️ Download report (.txt)", data=_report_text(ctx),
                               file_name="fault_rca_report.txt", mime="text/plain",
                               use_container_width=True)

        # ───────────────── Row 1: verdict + KPIs + gauge ─────────────────
        c = st.columns([2.7, 1, 1, 1, 1, 1.5])
        with c[0]:
            st.markdown(
                f"<div class='verdict' style='background:{sev_color}14;border:2px solid {sev_color}'>"
                f"<div style='display:flex;align-items:center;gap:14px'>"
                f"<div style='font-size:2.6rem'>{info['emoji']}</div>"
                f"<div><div style='font-size:1.3rem;font-weight:800;color:{sev_color}'>"
                f"Engine Status: {info['status']}</div>"
                f"<div style='color:#c3d0dc;font-size:0.88rem'>Confidence {conf * 100:.1f}% "
                f"&nbsp;|&nbsp; Severity {sev}</div></div></div>"
                f"<div style='margin-top:8px;color:#c3d0dc;font-size:0.84rem'>🔧 <b>Action:</b> {info['action']}</div>"
                f"<div style='margin-top:4px;color:#e8edf3;font-size:0.84rem'>⏱ <b>Priority:</b> {db['priority']}</div>"
                f"</div>", unsafe_allow_html=True)

        runner_name, runner_score = ranked[1]
        kpis = [
            (f"{conf * 100:.1f}%", "Confidence", "#4facfe"),
            (sev, "Fault severity", sev_color),
            (f"{(conf - runner_score) * 100:.1f}%", "Margin vs #2", "#4facfe"),
            (f"{runner_score * 100:.1f}%", "#2: " + runner_name.replace("_", " ").title(), "#a78bfa"),
        ]
        for col, (val, label, color) in zip(c[1:5], kpis):
            with col:
                st.markdown(f"<div class='kpi'><p class='kpi-v' style='color:{color}'>{val}</p>"
                            f"<p class='kpi-l'>{label}</p></div>", unsafe_allow_html=True)
        with c[5]:
            g = ctx["make_confidence_gauge"](conf, fault)
            g.update_layout(height=150, margin=dict(l=10, r=10, t=30, b=0))
            st.plotly_chart(g, use_container_width=True)

        # ───────────────── Row 2: waveform | spectrogram | probabilities ─────────────────
        r2 = st.columns([1.15, 1.15, 1.0])
        with r2[0]:
            with st.container(border=True, height=340):
                _panel_title("🎵 Audio waveform")
                w = ctx["make_waveform_chart"](ctx["y_audio"], ctx["sr_audio"])
                w.update_layout(title_text="", height=230, margin=dict(l=10, r=10, t=5, b=10))
                st.plotly_chart(w, use_container_width=True)
        with r2[1]:
            with st.container(border=True, height=340):
                _panel_title("🔬 Mel-spectrogram — what the AI sees")
                sp = ctx["make_spectrogram_chart"](ctx["y_audio"], ctx["sr_audio"])
                sp.axes[0].set_title("")          # panel already has a title
                st.pyplot(sp)
                plt.close(sp)
        with r2[2]:
            with st.container(border=True, height=340):
                _panel_title("📊 Fault probabilities")
                p = ctx["make_probability_chart"](scores)
                p.update_layout(title_text="", height=190, margin=dict(l=10, r=60, t=5, b=10))
                st.plotly_chart(p, use_container_width=True)
                medals = ["🥇", "🥈", "🥉"]
                chips = "".join(
                    _badge(f"{m} {fault_info[f]['emoji']} {f.replace('_', ' ').title()} {s * 100:.1f}%",
                           fault_info[f]["color"]) for m, (f, s) in zip(medals, ranked[:3]))
                st.markdown(chips, unsafe_allow_html=True)

        # ───────────────── Row 3: fishbone | 5-Why ─────────────────
        r3 = st.columns([1.7, 1])
        with r3[0]:
            with st.container(border=True, height=440):
                _panel_title("🐟 Fishbone (Ishikawa) diagram")
                head = db.get("fishbone_title", f"{title}\n(detected fault)")
                fig = draw_fishbone(head, db["fishbone"], figsize=(12.6, 4.9))
                st.pyplot(fig)
                plt.close(fig)
        with r3[1]:
            with st.container(border=True, height=440):
                _panel_title("❓ 5-Why analysis (example chain)")
                fw = db["five_why"]
                rows = (f"<div class='why-row'><div class='why-n' style='background:#7a1f1f;color:#fff'>!</div>"
                        f"<div><b style='color:#e74c3c'>Problem:</b> {fw['problem']}</div></div>")
                for i, why in enumerate(fw["whys"], start=1):
                    rows += (f"<div class='why-row'><div class='why-n'>{i}</div>"
                             f"<div><b style='color:#e8edf3'>Why {i}?</b> {why}</div></div>")
                rows += (f"<div class='why-row'><div class='why-n' style='background:#14532d;color:#fff'>✓</div>"
                         f"<div><b style='color:#2ecc71'>Root cause (hypothesis):</b> {fw['root']}</div></div>")
                st.markdown(rows, unsafe_allow_html=True)

        # ───────────────── Row 4: failure modes | corrective action | 7 QC tools ─────────────────
        r4 = st.columns([1, 1.1, 1])
        with r4[0]:
            with st.container(border=True, height=690):
                heading = ("⚠️ Ways a 'normal' result can still be wrong" if fault == "normal_engine"
                           else "⚠️ Possible failure modes")
                _panel_title(heading)
                html = ""
                for fm in db["failure_modes"]:
                    color = SEVERITY_COLOR.get(fm["risk"], "#4facfe")
                    html += (f"<div class='mini' style='border-left-color:{color}'>"
                             f"<b>{fm['mode']}</b> {_badge(fm['risk'], color)}<br>"
                             f"<b>Cause:</b> {fm['cause']}<br><b>Effect:</b> {fm['effect']}</div>")
                st.markdown(html, unsafe_allow_html=True)
        with r4[1]:
            with st.container(border=True, height=690):
                _panel_title("✅ Corrective action")
                st.markdown(f"<div class='mini' style='border-left-color:#e74c3c'><b>Priority:</b> {db['priority']}</div>",
                            unsafe_allow_html=True)
                colors = ["#e74c3c", "#f39c12", "#4facfe", "#2ecc71"]
                html = ""
                for (heading, steps), color in zip(db["actions"].items(), colors):
                    bullets = "<br>".join(f"• {s}" for s in steps)
                    html += (f"<div class='mini' style='border-left-color:{color}'>"
                             f"<b style='color:{color}'>{heading}</b><br>{bullets}</div>")
                st.markdown(html, unsafe_allow_html=True)
        with r4[2]:
            with st.container(border=True, height=690):
                _panel_title("🧰 7 basic QC tools — applied here")
                html = ""
                for name, what, apply_ in SEVEN_QC_TOOLS:
                    html += (f"<div class='qc-row'><b>{name}</b><br>"
                             f"<span style='color:#8b9dae'>{what}</span><br>"
                             f"→ {apply_.format(fault=title)}</div>")
                st.markdown(html, unsafe_allow_html=True)
                st.caption("5-Why is a companion technique, not one of the 7 basic tools.")

        st.caption("⚠️ Causes shown are hypotheses to investigate, not a confirmed diagnosis. "
                   "Confirm by inspection and follow your 8D / CAPA process.")

    with st.expander("🔍 Technical details — raw model output"):
        st.markdown(f"**Audio:** {ctx['sr_audio']:,} Hz · {len(ctx['y_audio']) / ctx['sr_audio']:.2f} s · "
                    f"{len(ctx['y_audio']):,} samples")
        st.markdown("**Top labels from the model:**")
        for pred in ctx["raw_preds"][:8]:
            pct = pred["score"] * 100
            bar = "█" * int(pct / 4) + "░" * (25 - int(pct / 4))
            st.text(f"  {pred['label']:40s} [{bar}] {pct:5.1f}%")
