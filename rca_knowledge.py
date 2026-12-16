"""
rca_knowledge.py
================
Root-cause-analysis (RCA) content for the Automotive Fault Detector.

WHAT THIS FILE DOES (plain English)
-----------------------------------
After the AI names a fault (e.g. "Bearing Wear"), this file shows three things:
  1. Possible failure modes   - the different ways that fault can happen
  2. RCA tools                - Fishbone diagram, 5-Why, and the 7 basic QC tools
  3. Corrective action        - what to do now, how to fix it, how to stop it
                                coming back, and how to prove the fix worked

IMPORTANT
---------
All content here is general engineering guidance written as a STARTING POINT.
The AI only hears a sound. Every cause below is a hypothesis that must be
confirmed by physical inspection, measurement and your company's own
procedures (8D / CAPA / service manual).
"""

import streamlit as st
import matplotlib.pyplot as plt

SEVERITY_COLOR = {"HIGH": "#e74c3c", "MEDIUM": "#f39c12", "LOW": "#2ecc71"}

# =============================================================================
# KNOWLEDGE BASE - one entry per fault class the app can predict
# =============================================================================
RCA_DB = {

    # ------------------------------------------------------------------ KNOCK
    "engine_knock": {
        "title": "Engine Knock",
        "priority": "URGENT - inspect before further driving",
        "failure_modes": [
            {"mode": "Detonation (spark knock)",
             "cause": "Low-octane fuel, over-advanced ignition timing, carbon build-up raising compression, lean mixture, overheating",
             "effect": "Damaged piston crown and ring lands, head-gasket failure",
             "risk": "HIGH"},
            {"mode": "Connecting-rod (big-end) bearing knock",
             "cause": "Worn bearing shell, oil starvation or low oil pressure, wrong oil viscosity",
             "effect": "Crankshaft journal damage, engine seizure",
             "risk": "HIGH"},
            {"mode": "Pre-ignition",
             "cause": "Hot spots (carbon deposits, wrong spark-plug heat range) igniting the mixture early",
             "effect": "Severe piston and valve damage in a short time",
             "risk": "HIGH"},
            {"mode": "Piston slap",
             "cause": "Worn bore or excess piston-to-bore clearance, mostly heard on a cold engine",
             "effect": "Scuffing, higher oil consumption",
             "risk": "MEDIUM"},
            {"mode": "Valve-train tick (often mistaken for knock)",
             "cause": "Low oil level, worn lifters or cam, excess valve lash",
             "effect": "Accelerated wear of cam and followers",
             "risk": "MEDIUM"},
        ],
        "fishbone": {
            "Machine":     ["Carbon deposits on piston", "Worn rod bearing", "Faulty knock sensor"],
            "Method":      ["Service interval missed", "Wrong ignition timing", "No fuel-quality check"],
            "Material":    ["Low-octane fuel", "Wrong oil viscosity", "Wrong spark-plug grade"],
            "Man":         ["Mixed fuel grades by driver", "Hard load at low rpm", "Late fault reporting"],
            "Measurement": ["Knock sensor out of range", "No oil-pressure check", "Subjective noise judgement"],
            "Environment": ["High ambient heat", "Stop-go traffic", "Poor fuel quality in region"],
        },
        "five_why": {
            "problem": "Metallic knocking heard under load.",
            "whys": [
                "Fuel burns uncontrollably before the flame front arrives (detonation).",
                "Cylinder temperature and pressure are higher than the fuel can tolerate.",
                "Carbon deposits on the piston crown raise compression, and fuel octane is marginal.",
                "Short-trip use and no deposit cleaning let the carbon build up.",
                "The service plan has no deposit or fuel-quality check, and a weak knock sensor went unnoticed.",
            ],
            "root": "Preventive-maintenance plan lacks a deposit / fuel-quality / knock-sensor check.",
        },
        "actions": {
            "Containment (do now)": [
                "Avoid heavy-load driving; stop if the knock is loud or continuous",
                "Check oil level and oil pressure immediately",
                "Use the manufacturer-specified fuel grade as a temporary measure",
            ],
            "Corrective (fix the cause)": [
                "Read fault codes; test the knock sensor and ignition timing",
                "Clean carbon deposits and injectors; fit spark plugs of the correct heat range",
                "If rod-bearing knock is confirmed: inspect or replace bearing shells and check crank journals",
            ],
            "Preventive (stop it returning)": [
                "Add fuel-quality and deposit check to the service plan",
                "Specify the correct oil grade at every service",
                "Feed warranty findings to engineering for knock-sensor / calibration review",
            ],
            "Verification (prove it worked)": [
                "Re-record the engine sound at the same load and rpm after repair",
                "Re-run this tool: expect 'Normal Engine' with high confidence",
                "Road-test and recheck fault codes and oil pressure",
            ],
        },
    },

    # ---------------------------------------------------------------- BEARING
    "bearing_wear": {
        "title": "Bearing Wear",
        "priority": "URGENT - safety-relevant if it is a wheel-hub bearing",
        "failure_modes": [
            {"mode": "Wheel-hub bearing spalling",
             "cause": "Water or dust entering through a failed seal, pothole impact, wrong preload or press-fit",
             "effect": "Play at the wheel, heat, ABS-sensor errors, wheel-end failure",
             "risk": "HIGH"},
            {"mode": "Water-pump bearing wear",
             "cause": "Coolant-seal leak, over-tight belt, contaminated coolant",
             "effect": "Coolant leak, loss of circulation, overheating",
             "risk": "HIGH"},
            {"mode": "Alternator bearing wear",
             "cause": "Heat, over-tight belt, grease breakdown, electrical arcing through the bearing",
             "effect": "Charging loss, seizure, belt damage",
             "risk": "MEDIUM"},
            {"mode": "Idler / tensioner pulley bearing",
             "cause": "Grease loss with age and mileage, pulley misalignment",
             "effect": "Belt-drive noise, belt failure",
             "risk": "MEDIUM"},
            {"mode": "A/C compressor clutch bearing",
             "cause": "Grease breakdown, clutch overloading",
             "effect": "Compressor seizure, belt damage",
             "risk": "MEDIUM"},
        ],
        "fishbone": {
            "Machine":     ["Worn rolling elements", "Misaligned shaft / pulley", "Seal failure"],
            "Method":      ["Wrong press-fit / preload", "Over-torqued axle nut", "Greasing interval missed"],
            "Material":    ["Low-grade grease", "Bearing steel defect", "Substandard seal"],
            "Man":         ["Impact from pothole", "Improper installation", "Noise ignored early"],
            "Measurement": ["No play / runout check", "No vibration trend", "Subjective noise judgement"],
            "Environment": ["Water / mud ingress", "Road salt and dust", "Heat near brakes"],
        },
        "five_why": {
            "problem": "High-pitched whine or growl that rises with speed.",
            "whys": [
                "The bearing raceway surface is damaged (spalling or pitting).",
                "The lubricant film broke down or was contaminated.",
                "The seal failed and let in water or dust, or the grease overheated.",
                "The seal was damaged at installation or faces a harsher environment than designed for.",
                "Installation procedure and seal specification were never checked against real operating conditions.",
            ],
            "root": "Installation procedure or seal specification not matched to the real operating environment.",
        },
        "actions": {
            "Containment (do now)": [
                "Limit speed and avoid long trips until inspected",
                "Lift the vehicle; check for play, roughness and heat at the suspect wheel or pulley",
                "Treat a hub bearing as safety-critical: do not drive on if play is noticeable",
            ],
            "Corrective (fix the cause)": [
                "Pinpoint the exact bearing (wheel, water pump, alternator, idler) by listening and spin-testing",
                "Replace the bearing (or whole hub / pump unit) with a spec part, correct tooling, torque and preload",
                "Inspect mating parts: shaft, seal, ABS tone ring, belt tension",
            ],
            "Preventive (stop it returning)": [
                "Add seal and play inspection to periodic service",
                "Train technicians on the press-fit and torque procedure",
                "If many claims share a pattern, review supplier lot and seal design (Pareto + stratification)",
            ],
            "Verification (prove it worked)": [
                "Re-record after repair under the same speed / load",
                "Re-run this tool: expect 'Normal Engine' with high confidence",
                "After a short road test, recheck temperature and play at the repaired part",
            ],
        },
    },

    # ------------------------------------------------------------------ BELT
    "belt_squeal": {
        "title": "Belt Squeal",
        "priority": "SOON - inspect at the next opportunity (urgent if charging or steering is affected)",
        "failure_modes": [
            {"mode": "Belt slip from low tension",
             "cause": "Weak or worn auto-tensioner, stretched belt",
             "effect": "Loss of charging, power steering or cooling; faster belt wear",
             "risk": "MEDIUM"},
            {"mode": "Glazed or aged belt",
             "cause": "Heat hardening, cracking, end of service life",
             "effect": "Squeal, then belt breakage",
             "risk": "MEDIUM"},
            {"mode": "Contaminated belt or pulleys",
             "cause": "Oil, coolant or water on the belt",
             "effect": "Slip and rubber degradation",
             "risk": "MEDIUM"},
            {"mode": "Pulley misalignment or damage",
             "cause": "Bent bracket, worn groove, wrong pulley",
             "effect": "Uneven belt wear, belt thrown off",
             "risk": "MEDIUM"},
            {"mode": "Seized or overloaded accessory",
             "cause": "Failing alternator, water pump, A/C compressor or power-steering pump",
             "effect": "Belt overheating and snapping; loss of several systems at once",
             "risk": "HIGH"},
        ],
        "fishbone": {
            "Machine":     ["Weak auto-tensioner", "Pulley misalignment", "Worn pulley groove"],
            "Method":      ["Belt not changed on time", "Tension not checked", "Wrong belt fitted"],
            "Material":    ["Aged / hardened rubber", "Wrong belt grade", "Oil or coolant on belt"],
            "Man":         ["Belt installed off-track", "Dressing used, not a fix", "Noise ignored"],
            "Measurement": ["No tension gauge reading", "No alignment check", "No belt-wear gauge use"],
            "Environment": ["Cold / damp start-ups", "Dust and mud", "High under-hood heat"],
        },
        "five_why": {
            "problem": "Loud squeal at start-up or when accessories load the belt.",
            "whys": [
                "The belt is slipping on a pulley.",
                "Belt tension is below spec, or contamination reduced friction.",
                "The tensioner spring is weak or the belt has stretched.",
                "The tensioner was not inspected when the belt was last replaced, or the belt exceeded its interval.",
                "The service checklist treats the belt as a stand-alone part.",
            ],
            "root": "Service checklist does not require tensioner and pulley inspection with every belt change.",
        },
        "actions": {
            "Containment (do now)": [
                "Do not rely on belt dressing as a fix; inspect for cracks, glazing and fraying",
                "Confirm charging, power steering and coolant temperature are normal",
            ],
            "Corrective (fix the cause)": [
                "Measure belt tension, tensioner spring force and pulley alignment",
                "Replace the belt and any worn tensioner or idler; clean or replace contaminated pulleys",
                "Find and fix any oil or coolant leak reaching the belt; check accessories turn freely",
            ],
            "Preventive (stop it returning)": [
                "Replace belt and tensioner / idlers together as a kit at the interval",
                "Add tensioner and alignment checks to the service checklist",
                "Track claims by belt supplier and lot (stratification)",
            ],
            "Verification (prove it worked)": [
                "Cold-start the engine and load the accessories (A/C on, steering at full lock) - listen",
                "Re-record and re-run this tool: expect 'Normal Engine' with high confidence",
                "Recheck belt tension after a short run-in",
            ],
        },
    },

    # --------------------------------------------------------------- EXHAUST
    "exhaust_leak": {
        "title": "Exhaust Leak",
        "priority": "SOON - URGENT if exhaust smell is noticed inside the cabin",
        "failure_modes": [
            {"mode": "Leak near the cabin (carbon-monoxide ingress)",
             "cause": "Cracked pipe or failed joint close to the floor or firewall",
             "effect": "Carbon monoxide entering the cabin - health hazard",
             "risk": "HIGH"},
            {"mode": "Manifold / header gasket failure",
             "cause": "Repeated heat cycles, loose studs, warped flange",
             "effect": "Ticking at cold start, O2-sensor errors, power loss",
             "risk": "MEDIUM"},
            {"mode": "Cracked manifold or down-pipe",
             "cause": "Thermal fatigue, vibration, corrosion",
             "effect": "Leak, noise, wrong sensor readings, emissions failure",
             "risk": "MEDIUM"},
            {"mode": "Flex-pipe (bellows) rupture",
             "cause": "Engine movement, fatigue, broken mounts",
             "effect": "Loud leak, extra strain on other exhaust parts",
             "risk": "MEDIUM"},
            {"mode": "Corroded pipe or muffler, loose clamp, broken hanger",
             "cause": "Road salt, moisture, impact, rubber hanger failure",
             "effect": "Holes, rattle, stress cracks",
             "risk": "LOW"},
        ],
        "fishbone": {
            "Machine":     ["Gasket seal lost", "Cracked manifold", "Broken hanger / mount"],
            "Method":      ["Studs not re-torqued", "Wrong gasket fitted", "Clamp reused"],
            "Material":    ["Thin-wall pipe corrosion", "Low-grade gasket", "Fatigue-prone weld"],
            "Man":         ["Over / under-tightened bolts", "Misaligned pipe fitted", "Leak ignored"],
            "Measurement": ["No smoke / leak test", "O2 sensor data unused", "Torque not recorded"],
            "Environment": ["Road salt and moisture", "Thermal cycling", "Rough roads / vibration"],
        },
        "five_why": {
            "problem": "Rhythmic puffing or hissing that follows the engine pulses.",
            "whys": [
                "Exhaust gas is escaping at a joint or crack.",
                "The gasket or clamp no longer gives enough sealing force.",
                "Repeated heat cycles and vibration loosened the fasteners or fatigued the joint.",
                "Fasteners were not re-torqued, and the gasket or material is marginal for thermal cycling.",
                "The assembly spec has no re-torque step, locking feature or leak test.",
            ],
            "root": "Assembly / service specification lacks a re-torque and leak-test step.",
        },
        "actions": {
            "Containment (do now)": [
                "Keep the cabin ventilated and do not idle in closed spaces - carbon-monoxide risk",
                "Inspect only when the exhaust is cool; it can cause severe burns",
            ],
            "Corrective (fix the cause)": [
                "Locate the leak by smoke test or inspection on a lift",
                "Replace the gasket, clamp or flex pipe, or repair the crack, per spec - new fasteners, specified torque",
                "Check hangers and mounts; fix any misalignment that strains the pipe",
            ],
            "Preventive (stop it returning)": [
                "Add re-torque and leak test to the assembly and service procedure",
                "Review gasket and material spec for thermal-cycle durability",
                "Monitor claims by build date and supplier (stratification, control chart)",
            ],
            "Verification (prove it worked)": [
                "Repeat the smoke test and idle sound check",
                "Re-record and re-run this tool: expect 'Normal Engine' with high confidence",
                "Check O2-sensor readings and fault codes after repair",
            ],
        },
    },

    # ---------------------------------------------------------------- NORMAL
    "normal_engine": {
        "title": "Normal Engine",
        "fishbone_title": "Missed fault\n(false 'normal')",
        "priority": "ROUTINE - no fault detected in this recording",
        "failure_modes": [
            {"mode": "Early-stage fault not yet audible",
             "cause": "Wear that is still below what the sound can reveal",
             "effect": "A fault appears later, between services",
             "risk": "LOW"},
            {"mode": "Intermittent noise",
             "cause": "Symptom appears only under load, when cold or hot - not during the recording",
             "effect": "Real fault is missed",
             "risk": "MEDIUM"},
            {"mode": "Background noise masking",
             "cause": "Traffic, wind or workshop noise; poor microphone position",
             "effect": "False 'normal' result",
             "risk": "MEDIUM"},
            {"mode": "Model limitation",
             "cause": "Model trained on limited or synthetic sounds; unfamiliar vehicle type",
             "effect": "Wrong result with misleading confidence",
             "risk": "MEDIUM"},
        ],
        "fishbone": {
            "Machine":     ["Incipient fault", "Intermittent defect", "Poor mic placement"],
            "Method":      ["Wrong rpm / load", "Recording too short", "No repeat recording"],
            "Material":    ["Low-quality audio file", "Phone mic limits", "Heavy compression"],
            "Man":         ["Handling noise", "Wrong vehicle labelled", "Inspection step skipped"],
            "Measurement": ["Model trained on little data", "Threshold not calibrated", "No ground-truth check"],
            "Environment": ["Traffic / workshop noise", "Wind or echo", "Cold-start-only symptom"],
        },
        "five_why": {
            "problem": "Customer reports a noise, but the tool says 'Normal Engine'.",
            "whys": [
                "The tool found no abnormal pattern in this clip.",
                "The symptom may be intermittent or absent at recording time.",
                "Recording conditions (rpm, load, temperature, microphone position) did not match the complaint.",
                "There is no standard procedure for recording a complaint sound.",
                "Recording is left to individual technicians.",
            ],
            "root": "No standard test-recording procedure tied to the customer's complaint conditions.",
        },
        "actions": {
            "Containment (do now)": [
                "No immediate action is needed from this recording alone",
            ],
            "Corrective (if a complaint remains)": [
                "Repeat the recording under the complaint conditions (load, rpm, cold or hot)",
                "Take 2-3 clips and compare the results",
                "Escalate to a physical inspection if the complaint persists",
            ],
            "Preventive (stop it returning)": [
                "Standardise recording: microphone position, rpm, load, duration",
                "Keep recordings of healthy vehicles as a baseline",
            ],
            "Verification (prove it worked)": [
                "Compare against the baseline recording",
                "Follow the routine service schedule",
            ],
        },
    },
}

# =============================================================================
# THE 7 BASIC QUALITY-CONTROL TOOLS  (+ how to use each on this finding)
# =============================================================================
# {fault} is replaced by the detected fault name.
SEVEN_QC_TOOLS = [
    ("1. Check Sheet",
     "A simple form to record how often and where problems happen.",
     "Log every {fault} detection: VIN, mileage, date, confidence score, technician, part supplier lot."),
    ("2. Pareto Chart",
     "Ranks causes by count or cost - the 'vital few' that give about 80% of the problem.",
     "Rank {fault} against the other fault types by warranty claim count and repair cost to decide what to fix first."),
    ("3. Cause-and-Effect (Fishbone)",
     "Groups possible causes under Machine, Method, Material, Man, Measurement, Environment.",
     "Shown above for {fault}. Brainstorm with the team and cross out causes the inspection rules out."),
    ("4. Histogram",
     "Shows how a measurement is spread out.",
     "Plot the spread of confidence scores or dominant frequency (Hz) for {fault} cases to see the typical range and outliers."),
    ("5. Scatter Diagram",
     "Checks whether two variables move together.",
     "Plot mileage (or temperature, speed) against noise level or frequency to see if {fault} gets worse with wear."),
    ("6. Control Chart",
     "Tracks a process over time with upper and lower limits to catch shifts.",
     "Track the weekly % of vehicles flagged with {fault}; a point outside the limits signals a process or supplier change."),
    ("7. Stratification",
     "Splits mixed data into groups to reveal hidden patterns.",
     "Split {fault} cases by vehicle model, build date, supplier lot, plant or region to see where they concentrate."),
]


# =============================================================================
# DRAWING: FISHBONE DIAGRAM
# =============================================================================
def draw_fishbone(head_text, causes, figsize=(12.6, 6.4)):
    """Draw an Ishikawa (fishbone) diagram. `causes` = {category: [3 short causes]}"""
    bg = "#0d1f33"
    fig, ax = plt.subplots(figsize=figsize, facecolor=bg)
    ax.set_facecolor(bg)
    ax.set_xlim(0, 12.6)
    ax.set_ylim(-4.3, 4.3)
    ax.axis("off")

    # spine (the main horizontal arrow) and head (the problem)
    ax.annotate("", xy=(10.2, 0), xytext=(0.3, 0),
                arrowprops=dict(arrowstyle="-|>", color="#4facfe", lw=2.6))
    ax.text(10.35, 0, head_text, va="center", ha="left", fontsize=10.5,
            fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.5", fc="#7a1f1f", ec="#e74c3c"))

    categories = list(causes.keys())
    rows = [(categories[:3], +1), (categories[3:6], -1)]
    xs = [3.6, 6.4, 9.2]                      # where each bone meets the spine

    for names, sign in rows:
        for name, x_end in zip(names, xs):
            x0, y0 = x_end - 1.3, sign * 3.4  # outer end of the bone
            ax.plot([x0, x_end], [y0, 0], color="#4facfe", lw=1.8)
            ax.text(x0, y0 + sign * 0.3, name, ha="center", va="center",
                    fontsize=10.5, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#1e3a5f", ec="#4facfe"))
            for k, cause in enumerate(causes[name][:3]):
                t = 0.25 + 0.25 * k           # position along the bone
                px = x0 + (x_end - x0) * t
                py = y0 + (0 - y0) * t
                ax.plot([px - 0.45, px], [py, py], color="#8b9dae", lw=1.1)
                ax.text(px - 0.5, py, cause, ha="right", va="center",
                        fontsize=8.6, color="#e8edf3")

    plt.tight_layout(pad=0.3)
    return fig


# =============================================================================
# STREAMLIT RENDERING
# =============================================================================
def _card(title, body, color="#4facfe"):
    return (f'<div class="fault-card" style="border-left:4px solid {color}">'
            f'<p class="fault-card-title">{title}</p>'
            f'<p class="fault-card-desc">{body}</p></div>')


def render_rca_sections(fault_key, confidence):
    """Show the 3 sections (failure modes / RCA tools / corrective action)."""
    db = RCA_DB.get(fault_key)
    if db is None:
        return
    title = db["title"]

    st.markdown('<p class="section-title">🛠️ Step 3 — Failure Modes, Root Cause Analysis '
                '&amp; Corrective Action</p>', unsafe_allow_html=True)
    st.markdown(
        '<div class="info-box">These are <strong>possible</strong> causes to investigate, not a confirmed '
        'diagnosis. The AI only hears a sound - confirm every cause by inspection and measurement, '
        'and follow your company\'s 8D / CAPA process.</div>', unsafe_allow_html=True)
    if confidence < 0.60:
        st.warning(f"Confidence is {confidence*100:.0f}% (below 60%). Treat '{title}' as a hypothesis - "
                   "re-record and confirm before acting.")

    tab_modes, tab_rca, tab_action = st.tabs([
        "⚠️ Possible Failure Modes",
        "🔍 RCA Tools: Fishbone · 5-Why · 7 QC",
        "✅ Corrective Action",
    ])

    # ---- Tab 1: failure modes ------------------------------------------------
    with tab_modes:
        heading = ("Ways a normal-sounding result can still be wrong" if fault_key == "normal_engine"
                   else f"Ways '{title}' can occur")
        st.markdown(f"**{heading}** (risk level in colour):")
        for fm in db["failure_modes"]:
            color = SEVERITY_COLOR.get(fm["risk"], "#4facfe")
            body = (f"<strong>Typical cause:</strong> {fm['cause']}<br>"
                    f"<strong>Effect:</strong> {fm['effect']}")
            st.markdown(_card(f"{fm['mode']} &nbsp;<span style='color:{color};font-size:0.8rem'>"
                              f"[{fm['risk']} risk]</span>", body, color), unsafe_allow_html=True)

    # ---- Tab 2: RCA tools ----------------------------------------------------
    with tab_rca:
        st.markdown("#### 1. Fishbone (Ishikawa) diagram")
        head = db.get("fishbone_title", f"{title}\n(detected fault)")
        fig = draw_fishbone(head, db["fishbone"])
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("#### 2. 5-Why analysis")
        st.caption("Example chain. Replace each answer with what the evidence shows at the vehicle.")
        fw = db["five_why"]
        st.markdown(_card("Problem", fw["problem"], "#e74c3c"), unsafe_allow_html=True)
        for i, why in enumerate(fw["whys"], start=1):
            st.markdown(_card(f"Why {i}?", why, "#4facfe"), unsafe_allow_html=True)
        st.markdown(_card("Root cause (hypothesis)", fw["root"], "#2ecc71"), unsafe_allow_html=True)

        st.markdown("#### 3. The 7 basic QC tools - applied to this finding")
        rows = ""
        for name, what, apply_ in SEVEN_QC_TOOLS:
            rows += (f"<tr><td style='padding:8px;vertical-align:top;color:#4facfe;font-weight:700'>{name}</td>"
                     f"<td style='padding:8px;vertical-align:top;color:#8b9dae'>{what}</td>"
                     f"<td style='padding:8px;vertical-align:top;color:#e8edf3'>{apply_.format(fault=title)}</td></tr>")
        st.markdown(
            "<table style='width:100%;border-collapse:collapse;background:#0d1f33;border:1px solid #1e3a5f'>"
            "<tr style='background:#1e3a5f;color:#e8edf3'><th style='padding:8px;text-align:left'>Tool</th>"
            "<th style='padding:8px;text-align:left'>What it shows</th>"
            "<th style='padding:8px;text-align:left'>How to use it here</th></tr>"
            f"{rows}</table>", unsafe_allow_html=True)
        st.caption("5-Why is a companion technique, not one of the 7 basic tools. "
                   "Some textbooks list a flow chart or run chart in place of stratification.")

    # ---- Tab 3: corrective action -------------------------------------------
    with tab_action:
        st.markdown(f"**Priority:** {db['priority']}")
        colors = ["#e74c3c", "#f39c12", "#4facfe", "#2ecc71"]
        for (heading, steps), color in zip(db["actions"].items(), colors):
            body = "<br>".join(f"• {s}" for s in steps)
            st.markdown(_card(heading, body, color), unsafe_allow_html=True)


def rca_report_text(fault_key):
    """Plain-text version of the three sections, for the downloadable report."""
    db = RCA_DB.get(fault_key)
    if db is None:
        return ""
    out = ["POSSIBLE FAILURE MODES", "----------------------"]
    for fm in db["failure_modes"]:
        out.append(f"  [{fm['risk']}] {fm['mode']}")
        out.append(f"       cause : {fm['cause']}")
    out += ["", "5-WHY (example chain - confirm with evidence)", "---------------------------------------------"]
    out.append(f"  Problem: {db['five_why']['problem']}")
    for i, w in enumerate(db["five_why"]["whys"], start=1):
        out.append(f"  Why {i}: {w}")
    out.append(f"  Root cause (hypothesis): {db['five_why']['root']}")
    out += ["", f"CORRECTIVE ACTION  (priority: {db['priority']})", "-" * 44]
    for heading, steps in db["actions"].items():
        out.append(f"  {heading}")
        out += [f"    - {s}" for s in steps]
    out += ["", "Note: all causes above are hypotheses. Confirm by inspection and follow your 8D / CAPA process."]
    return "\n".join(out)
