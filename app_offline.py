# =============================================================================
#  🚗 AUTOMOTIVE AUDIO FAULT CLASSIFIER — PHASE 2 (Streamlit App)
#  File: app.py
# =============================================================================
#
#  HOW TO RUN THIS APP:
#  ─────────────────────
#  1. Make sure you have completed Phase 1 in Google Colab and downloaded:
#       - model_config.json
#
#  2. Install requirements:
#       pip install streamlit transformers librosa soundfile numpy
#                   matplotlib plotly torch torchaudio
#
#  3. Run the app:
#       streamlit run app.py
#
#  4. Your browser will open automatically at http://localhost:8501
#
#  WHAT THIS APP DOES:
#  ─────────────────────
#  Think of it as a digital mechanic's assistant:
#  - You upload or record an audio file (e.g., engine sound)
#  - The app draws the sound as a waveform (so you can see it)
#  - It plays the sound so you can hear it
#  - The AI model analyses it and tells you: what fault is detected?
#  - It shows a confidence score and probability bar chart
#
# =============================================================================

# ── Standard Python imports ───────────────────────────────────────────────────
import streamlit as st          # the web app framework
import numpy as np              # number maths
import matplotlib.pyplot as plt # charts
import librosa                  # audio processing
import librosa.display          # audio visualisation
import soundfile as sf          # reading/writing audio
import io                       # handling file data in memory
import json                     # reading the config file
import os                       # file path operations
import warnings
warnings.filterwarnings("ignore")

# ── Third-party imports ───────────────────────────────────────────────────────
import plotly.graph_objects as go   # interactive charts
from transformers import pipeline   # Hugging Face models
from rca_knowledge import render_rca_sections, rca_report_text   # failure modes, RCA tools, corrective action
from dashboard import render_dashboard                           # one-page PC dashboard

# =============================================================================
# ⚙️ PAGE CONFIGURATION
# =============================================================================
# This must be the FIRST Streamlit command in the file.
# It sets the browser tab title, icon, and sidebar state.
# =============================================================================

st.set_page_config(
    page_title = "🚗 AutoFault Detector",
    page_icon  = "🚗",
    layout     = "wide",        # use full screen width
    initial_sidebar_state = "expanded"
)

# =============================================================================
# 🎨 CUSTOM CSS STYLING
# =============================================================================
# CSS = Cascading Style Sheets — controls how things look
# We inject custom CSS to make the app look professional
# =============================================================================

st.markdown("""
<style>
  /* ── Overall page background ── */
  .stApp {
    background: linear-gradient(135deg, #0a0f1e 0%, #0d1b2a 50%, #0a0f1e 100%);
    color: #e8edf3;
  }

  /* ── Main title block ── */
  .hero-block {
    background: linear-gradient(135deg, #0d2137 0%, #1a2f4a 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 24px;
    text-align: center;
  }
  .hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(90deg, #4facfe, #a8edea);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 6px 0;
  }
  .hero-subtitle {
    color: #8b9dae;
    font-size: 1.05rem;
    margin: 0;
  }

  /* ── Result box (changes colour based on fault type) ── */
  .result-box {
    border-radius: 14px;
    padding: 22px 28px;
    text-align: center;
    margin: 16px 0;
  }
  .result-box.normal {
    background: #0d2a1a;
    border: 2px solid #2ecc71;
  }
  .result-box.fault {
    background: #2a0d0d;
    border: 2px solid #e74c3c;
  }
  .result-box.warning {
    background: #2a200d;
    border: 2px solid #f39c12;
  }
  .result-label {
    font-size: 2rem;
    font-weight: 800;
    margin: 0 0 4px 0;
  }
  .result-sublabel {
    font-size: 1.1rem;
    opacity: 0.75;
    margin: 0;
  }

  /* ── Metric cards ── */
  .metric-card {
    background: #0d1f33;
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 16px 20px;
    text-align: center;
    margin-bottom: 10px;
  }
  .metric-value {
    font-size: 2.2rem;
    font-weight: 800;
    color: #4facfe;
    margin: 0;
  }
  .metric-label {
    font-size: 0.82rem;
    color: #8b9dae;
    margin: 4px 0 0 0;
  }

  /* ── Section headers ── */
  .section-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #4facfe;
    margin: 18px 0 8px 0;
    border-bottom: 1px solid #1e3a5f;
    padding-bottom: 5px;
  }

  /* ── Info boxes ── */
  .info-box {
    background: #0d1a2a;
    border-left: 4px solid #4facfe;
    border-radius: 8px;
    padding: 10px 15px;
    margin: 8px 0;
    font-size: 0.9rem;
    color: #8ecbf0;
  }

  /* ── Fault description cards ── */
  .fault-card {
    background: #0d1f33;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 14px 18px;
    margin: 6px 0;
  }
  .fault-card-title {
    font-weight: 700;
    color: #e8edf3;
    margin-bottom: 4px;
  }
  .fault-card-desc {
    font-size: 0.88rem;
    color: #8b9dae;
  }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# 📌 CONSTANTS & CONFIGURATION
# =============================================================================

SAMPLE_RATE = 16000   # 16,000 Hz — standard for speech/audio AI models
DURATION    = 3       # seconds of audio to analyse

# Fault categories, colours, icons, and descriptions
# These describe what each fault MEANS for the mechanic
FAULT_INFO = {
    "engine_knock": {
        "color"      : "#e74c3c",
        "emoji"      : "🔴",
        "status"     : "FAULT — Engine Knock",
        "severity"   : "HIGH",
        "description": "Metallic pinging/knocking sound caused by premature fuel ignition. Can cause severe engine damage if ignored.",
        "action"     : "Stop vehicle immediately. Check fuel octane rating, ignition timing, and carbon deposits."
    },
    "bearing_wear": {
        "color"      : "#e67e22",
        "emoji"      : "🟠",
        "status"     : "FAULT — Bearing Wear",
        "severity"   : "HIGH",
        "description": "High-frequency whining or grinding from worn bearing surfaces. Progressive damage leads to component seizure.",
        "action"     : "Schedule immediate inspection. Identify which bearing (wheel, engine, alternator) and replace."
    },
    "belt_squeal": {
        "color"      : "#f1c40f",
        "emoji"      : "🟡",
        "status"     : "WARNING — Belt Squeal",
        "severity"   : "MEDIUM",
        "description": "High-pitched squealing from a slipping, worn, or misaligned drive belt (serpentine, timing, or accessory belt).",
        "action"     : "Inspect belt tension and condition. Apply belt dressing as temporary fix. Replace if cracked or worn."
    },
    "normal_engine": {
        "color"      : "#2ecc71",
        "emoji"      : "🟢",
        "status"     : "NORMAL — Engine Healthy",
        "severity"   : "NONE",
        "description": "Regular engine rhythm detected. Sound pattern matches expected operation for a healthy powertrain.",
        "action"     : "No action required. Continue standard maintenance schedule."
    },
    "exhaust_leak": {
        "color"      : "#3498db",
        "emoji"      : "🔵",
        "status"     : "WARNING — Exhaust Leak",
        "severity"   : "MEDIUM",
        "description": "Rhythmic puffing or ticking from escaping exhaust gases. Can cause CO poisoning and reduced performance.",
        "action"     : "Inspect exhaust manifold, gaskets, and pipe joints. Seal leak promptly to prevent CO exposure."
    },
}

FAULT_CLASSES = list(FAULT_INFO.keys())

# =============================================================================
# 🤖 MODEL LOADING — using @st.cache_resource
# =============================================================================
#
# @st.cache_resource means: "Load this once and keep it in memory."
# Without this, the model would re-download every time you upload a new file!
# The first load takes ~30–60 seconds. After that it's instant.
#
# =============================================================================

# =============================================================================
# OFFLINE STAND-IN  (used ONLY when the Hugging Face AST model cannot be loaded)
# =============================================================================
# A tiny MFCC + Random Forest model trained on synthetic sounds. It is NOT the
# AST model. It copies the pipeline's output format so the rest of the app
# (charts, result box, report) works unchanged.
from sklearn.ensemble import RandomForestClassifier


class StandInClassifier:
    is_standin = True   # Streamlit re-creates this class on every rerun, so isinstance() is unreliable
    LABELS = {
        "engine_knock" : "Knock",
        "bearing_wear" : "Whirring",
        "belt_squeal"  : "Squeal",
        "normal_engine": "Engine",
        "exhaust_leak" : "Exhaust",
    }

    @staticmethod
    def _norm(a):
        return a / (np.max(np.abs(a)) + 1e-9)

    def _synth(self, cls, rng):
        sr, dur = SAMPLE_RATE, DURATION
        t = np.linspace(0, dur, sr * dur)
        if cls == "engine_knock":
            knock = np.zeros_like(t)
            for kt in np.arange(0.1, dur, 0.12):
                i, bl = int(kt * sr), int(0.03 * sr)
                b = np.exp(-np.linspace(0, 10, bl)) * rng.standard_normal(bl)
                e = min(i + bl, len(knock)); knock[i:e] += b[:e - i] * 0.8
            a = 0.3 * np.sin(2*np.pi*80*t) + knock + 0.05 * rng.standard_normal(len(t))
        elif cls == "bearing_wear":
            f = 1200 + 50 * np.sin(2*np.pi*3*t)
            rough = 0.3 * np.convolve(rng.standard_normal(len(t)), np.ones(5)/5, mode="same")
            a = 0.4 * np.sin(2*np.pi*f*t) + rough + 0.15 * np.sin(2*np.pi*150*t)
        elif cls == "belt_squeal":
            p = 3200 + 200 * np.sin(2*np.pi*1.5*t)
            a = (0.6 * np.sin(2*np.pi*p*t) * (0.5 + 0.5*np.sin(2*np.pi*0.8*t))
                 + 0.05 * rng.standard_normal(len(t)))
        elif cls == "normal_engine":
            a = (0.5*np.sin(2*np.pi*25*t) + 0.25*np.sin(2*np.pi*50*t)
                 + 0.12*np.sin(2*np.pi*75*t) + 0.06*np.sin(2*np.pi*100*t)
                 + 0.04 * rng.standard_normal(len(t)))
        else:  # exhaust_leak
            puff = np.zeros_like(t)
            for pt in np.arange(0.05, dur, 0.08):
                i, bl = int(pt * sr), int(0.04 * sr)
                b = np.exp(-np.linspace(0, 8, bl)) * 0.5
                e = min(i + bl, len(puff)); puff[i:e] += b[:e - i]
            hiss = 0.2 * rng.standard_normal(len(t)) * (0.6 + 0.4*np.abs(np.sin(2*np.pi*5*t)))
            a = 0.2 * np.sin(2*np.pi*30*t) + puff + hiss
        return self._norm(a)

    @staticmethod
    def _features(y):
        mf = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=20)
        return np.concatenate([mf.mean(axis=1), mf.std(axis=1)])

    def __init__(self):
        rng = np.random.default_rng(0)
        X, y = [], []
        for cls in FAULT_CLASSES:
            for _ in range(24):
                X.append(self._features(self._synth(cls, rng)))
                y.append(cls)
        self.rf = RandomForestClassifier(n_estimators=150, random_state=0).fit(np.array(X), y)

    def __call__(self, path):
        y, _ = librosa.load(path, sr=SAMPLE_RATE, duration=DURATION)
        if len(y) < SAMPLE_RATE * DURATION:
            y = np.pad(y, (0, SAMPLE_RATE * DURATION - len(y)))
        proba = self.rf.predict_proba([self._features(y)])[0]
        out = [{"label": self.LABELS[c], "score": float(p)} for c, p in zip(self.rf.classes_, proba)]
        return sorted(out, key=lambda d: -d["score"])


@st.cache_resource(show_spinner=False)
def load_classifier():
    """Try the real AST model from Hugging Face; fall back to the offline stand-in."""
    try:
        return pipeline(
            task    = "audio-classification",
            model   = "MIT/ast-finetuned-audioset-10-10-0.4593",
            top_k   = 10,
        )
    except Exception:
        return StandInClassifier()


def using_standin():
    return getattr(load_classifier(), "is_standin", False)

# AudioSet keyword → our fault mapping
AUDIOSET_KEYWORDS = {
    "engine_knock" : ["knock", "knocking", "thump", "bang", "impact", "rattle", "clatter", "ping", "clunk"],
    "bearing_wear" : ["whir", "whirring", "hiss", "buzz", "buzzing", "grinding", "mechanical", "friction"],
    "belt_squeal"  : ["squeak", "squeaking", "squeal", "squealing", "screech", "shriek", "high-pitched"],
    "normal_engine": ["engine", "motor", "car", "vehicle", "automobile", "driving", "idling", "running"],
    "exhaust_leak" : ["exhaust", "muffler", "pipe", "hiss", "leak", "puff", "steam", "gas"],
}

def map_predictions_to_faults(raw_preds):
    """Convert Hugging Face AudioSet predictions → our fault scores."""
    fault_scores = {f: 0.0 for f in FAULT_CLASSES}
    total        = 0.0

    for pred in raw_preds:
        label_lower = pred["label"].lower()
        score       = pred["score"]
        matched     = False
        for fault, keywords in AUDIOSET_KEYWORDS.items():
            if any(kw in label_lower for kw in keywords):
                fault_scores[fault] += score
                total               += score
                matched              = True
                break
        if not matched:
            fault_scores["normal_engine"] += score * 0.3
            total                         += score * 0.3

    if total < 0.01:
        # fallback: distribute evenly
        for f in FAULT_CLASSES:
            fault_scores[f] = 0.2
        total = 1.0

    # normalise to 100%
    for f in fault_scores:
        fault_scores[f] = fault_scores[f] / total

    return fault_scores


def run_inference(audio_bytes):
    """
    Full pipeline: bytes → numpy array → model → fault scores.

    PARAMETERS:
    - audio_bytes : raw bytes from the uploaded file

    RETURNS:
    - y            : numpy array of audio samples
    - sr           : sample rate
    - fault_scores : dict of {fault_class: probability}
    - raw_preds    : raw Hugging Face model output
    """
    # Load audio from memory (no temp files needed)
    audio_io = io.BytesIO(audio_bytes)
    y, sr    = librosa.load(audio_io, sr=SAMPLE_RATE, duration=DURATION)

    # Pad if shorter than DURATION
    if len(y) < SAMPLE_RATE * DURATION:
        y = np.pad(y, (0, SAMPLE_RATE * DURATION - len(y)))

    # Save to a temp .wav so transformers pipeline can read it
    tmp_path = "/tmp/upload_audio.wav"
    sf.write(tmp_path, y, SAMPLE_RATE)

    # Run model
    classifier = load_classifier()
    raw_preds  = classifier(tmp_path)

    # Map to our faults
    fault_scores = map_predictions_to_faults(raw_preds)

    return y, sr, fault_scores, raw_preds


# =============================================================================
# 📊 CHART FUNCTIONS
# =============================================================================

def make_waveform_chart(y, sr):
    """
    Create an interactive waveform plot using Plotly.
    A waveform shows how loud the sound is at each moment in time.
    """
    time_axis = np.linspace(0, len(y) / sr, len(y))

    fig = go.Figure()

    # Filled area under the waveform
    fig.add_trace(go.Scatter(
        x    = time_axis,
        y    = y,
        fill = 'tozeroy',
        line = dict(color='#4facfe', width=0.8),
        fillcolor = 'rgba(79,172,254,0.12)',
        name = 'Waveform',
    ))

    fig.update_layout(
        title           = "🎵 Audio Waveform — Amplitude over Time",
        xaxis_title     = "Time (seconds)",
        yaxis_title     = "Amplitude",
        paper_bgcolor   = '#0d1f33',
        plot_bgcolor    = '#0a1628',
        font_color      = '#8b9dae',
        height          = 200,
        margin          = dict(l=10, r=10, t=40, b=10),
        xaxis           = dict(gridcolor='#1e3a5f'),
        yaxis           = dict(gridcolor='#1e3a5f'),
        showlegend      = False,
    )
    return fig


def make_spectrogram_chart(y, sr):
    """
    Create a Mel-Spectrogram image using matplotlib.

    WHAT IS A MEL-SPECTROGRAM?
    A regular photo shows colour at each pixel.
    A spectrogram shows LOUDNESS at each (time, frequency) point.
    The AI model reads this like an image — it 'looks' at the sound.
    """
    fig, ax = plt.subplots(figsize=(8, 3), facecolor='#0d1f33')
    ax.set_facecolor('#0a1628')

    mel    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    img = librosa.display.specshow(
        mel_db, sr=sr,
        x_axis='time', y_axis='mel',
        ax=ax, cmap='magma', fmax=8000
    )
    plt.colorbar(img, ax=ax, format='%+2.0f dB')

    ax.set_title("🔬 Mel-Spectrogram — What the AI Model Sees",
                 color='#e8edf3', fontsize=11, pad=8)
    ax.tick_params(colors='#8b9dae')
    ax.set_xlabel("Time (s)", color='#8b9dae')
    ax.set_ylabel("Frequency (Hz)", color='#8b9dae')
    for spine in ax.spines.values():
        spine.set_edgecolor('#1e3a5f')

    plt.tight_layout()
    return fig


def make_probability_chart(fault_scores):
    """
    Create a horizontal bar chart showing probability for each fault type.
    The longest bar = the most likely fault.
    """
    # Sort faults by score (highest first)
    sorted_faults = sorted(fault_scores.items(), key=lambda x: x[1], reverse=True)

    faults  = [f.replace("_", " ").title() for f, _ in sorted_faults]
    scores  = [s * 100 for _, s in sorted_faults]
    colors  = [FAULT_INFO[f]["color"] for f, _ in sorted_faults]
    emojis  = [FAULT_INFO[f]["emoji"] for f, _ in sorted_faults]
    labels  = [f"{e} {name}" for e, name in zip(emojis, faults)]

    top_fault = sorted_faults[0][0]
    edge_colors = ['gold' if f == top_fault else 'rgba(0,0,0,0)' for f, _ in sorted_faults]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x           = scores,
        y           = labels,
        orientation = 'h',
        marker = dict(
            color       = colors,
            opacity     = 0.85,
            line        = dict(color=edge_colors, width=2),
        ),
        text      = [f"  {s:.1f}%" for s in scores],
        textposition = 'outside',
        textfont  = dict(color='#8b9dae', size=12),
    ))

    fig.update_layout(
        title         = "📊 Fault Probability Distribution",
        title_font    = dict(color='#e8edf3', size=14),
        xaxis_title   = "Probability (%)",
        paper_bgcolor = '#0d1f33',
        plot_bgcolor  = '#0a1628',
        font_color    = '#8b9dae',
        height        = 320,
        margin        = dict(l=10, r=80, t=50, b=10),
        xaxis         = dict(gridcolor='#1e3a5f', range=[0, 115]),
        yaxis         = dict(gridcolor='#1e3a5f'),
    )
    return fig


def make_confidence_gauge(confidence, fault_class):
    """
    Create a speedometer-style gauge showing confidence score.
    Green = high confidence. Red = low confidence.
    """
    color = FAULT_INFO[fault_class]["color"]

    fig = go.Figure(go.Indicator(
        mode  = "gauge+number+delta",
        value = confidence * 100,
        title = {"text": "Confidence Score", "font": {"color": "#e8edf3", "size": 14}},
        number= {"suffix": "%", "font": {"color": color, "size": 32}},
        gauge = {
            "axis"      : {"range": [0, 100], "tickcolor": "#8b9dae",
                           "tickfont": {"color": "#8b9dae"}},
            "bar"       : {"color": color},
            "bgcolor"   : "#0a1628",
            "bordercolor": "#1e3a5f",
            "steps"     : [
                {"range": [0,  40], "color": "#2a0d0d"},
                {"range": [40, 70], "color": "#2a200d"},
                {"range": [70, 100],"color": "#0d2a1a"},
            ],
            "threshold" : {
                "line"     : {"color": "white", "width": 3},
                "thickness": 0.75,
                "value"    : confidence * 100
            }
        }
    ))

    fig.update_layout(
        paper_bgcolor = '#0d1f33',
        font_color    = '#8b9dae',
        height        = 220,
        margin        = dict(l=10, r=10, t=10, b=10),
    )
    return fig


# =============================================================================
# 🏗️ SIDEBAR
# =============================================================================
# The sidebar appears on the left side of the screen.
# We use it for model info and fault reference.
# =============================================================================

with st.sidebar:
    st.markdown("## 🔧 AutoFault Detector")
    st.markdown("---")

    # Model loading status
    with st.spinner("Loading AI model... (first run ~60 sec)"):
        try:
            classifier = load_classifier()
            if using_standin():
                st.warning("⚠️ OFFLINE STAND-IN MODEL\n\nThe Hugging Face AST model could not be loaded here, "
                           "so a small MFCC + Random Forest model is used instead. "
                           "Not the AST model.")
            else:
                st.success("✅ AI Model Ready")
                st.caption("Model: Audio Spectrogram Transformer\nSource: Hugging Face")
        except Exception as e:
            st.error(f"❌ Model failed to load:\n{e}")

    st.markdown("---")
    view_choice = st.radio(
        "🖥️ View mode",
        ["📊 Dashboard (PC view)", "📄 Detailed (scroll + tabs)"],
        index=0,
        help="Dashboard puts the result and all RCA content on one wide page. "
             "Detailed is the longer scrolling page with tabs.",
    )
    st.markdown("---")
    st.markdown("### 📖 Fault Reference Guide")

    for fault_key, info in FAULT_INFO.items():
        severity_color = {
            "HIGH": "🔴", "MEDIUM": "🟡", "NONE": "🟢"
        }.get(info["severity"], "⚪")

        with st.expander(f"{info['emoji']} {fault_key.replace('_',' ').title()}"):
            st.markdown(f"**Severity:** {severity_color} {info['severity']}")
            st.markdown(f"**Signs:** {info['description']}")
            st.markdown(f"**Action:** {info['action']}")

    st.markdown("---")
    st.markdown("### ℹ️ How It Works")
    st.markdown("""
    1. **Upload** an audio file (.wav / .mp3)
    2. **AI reads** the sound as a spectrogram image
    3. **Model predicts** the most likely fault type
    4. **Results show** confidence score + probability chart
    """)
    st.caption("Model: MIT/ast-finetuned-audioset-10-10-0.4593")

# =============================================================================
# 🏠 MAIN PAGE
# =============================================================================

# ── Hero Header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-block">
  <p class="hero-title">🚗 Automotive Fault Detector</p>
  <p class="hero-subtitle">
    Upload a vehicle audio recording — AI instantly identifies engine faults,
    bearing wear, belt issues, and more
  </p>
</div>
""", unsafe_allow_html=True)

# ── Input Section ─────────────────────────────────────────────────────────────
st.markdown('<p class="section-title">🎙️ Step 1 — Upload or Generate Audio</p>',
            unsafe_allow_html=True)

tab_upload, tab_generate, tab_demo = st.tabs([
    "📁 Upload Audio File",
    "🔧 Generate Test Sample",
    "🎭 Run Demo (all faults)"
])

audio_bytes = None
audio_label = None   # true label (only known for generated samples)

# ── Tab 1: Upload a real audio file ──────────────────────────────────────────
with tab_upload:
    st.markdown("""
    <div class="info-box">
    🎤 Record engine sounds on your phone and upload the file here.
    Supported formats: WAV, MP3, OGG, FLAC, M4A — any duration works.
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        label  = "Drop your audio file here or click to browse",
        type   = ["wav", "mp3", "ogg", "flac", "m4a"],
        help   = "Record vehicle sounds on your phone, transfer to PC, then upload here."
    )

    if uploaded_file is not None:
        audio_bytes = uploaded_file.read()
        st.audio(audio_bytes, format="audio/wav")
        st.success(f"✅ Loaded: **{uploaded_file.name}** "
                   f"({len(audio_bytes)/1024:.1f} KB)")


# ── Tab 2: Generate a synthetic test sample on-the-fly ───────────────────────
with tab_generate:
    st.markdown("""
    <div class="info-box">
    🔧 No audio file? Generate a synthetic test sample instantly.
    Choose a fault type to create a mathematically modelled audio sample.
    </div>
    """, unsafe_allow_html=True)

    col_sel, col_btn = st.columns([2, 1])

    with col_sel:
        selected_fault = st.selectbox(
            "Choose fault type to generate",
            options      = FAULT_CLASSES,
            format_func  = lambda x: f"{FAULT_INFO[x]['emoji']} {x.replace('_',' ').title()}"
        )

    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        generate_btn = st.button("🎵 Generate Audio", use_container_width=True)

    if generate_btn or st.session_state.get("last_generated_fault") == selected_fault:
        # ── Generate the audio signal ──────────────────────────────────────
        sr  = SAMPLE_RATE
        dur = DURATION
        t   = np.linspace(0, dur, sr * dur)

        if selected_fault == "engine_knock":
            base  = 0.3 * np.sin(2 * np.pi * 80 * t)
            knock = np.zeros_like(t)
            for kt in np.arange(0.1, dur, 0.12):
                idx = int(kt * sr)
                if idx < len(knock):
                    bl = int(0.03 * sr)
                    burst = np.exp(-np.linspace(0, 10, bl)) * np.random.randn(bl) * 0.8
                    knock[idx:min(idx+bl, len(knock))] += burst[:min(bl, len(knock)-idx)]
            audio = base + knock + 0.05 * np.random.randn(len(t))

        elif selected_fault == "bearing_wear":
            freq_var = 1200 + 50 * np.sin(2 * np.pi * 3 * t)
            audio    = (0.4 * np.sin(2 * np.pi * freq_var * t)
                       + 0.3 * np.random.randn(len(t))
                       + 0.15 * np.sin(2 * np.pi * 150 * t))

        elif selected_fault == "belt_squeal":
            pitch_wb = 3200 + 200 * np.sin(2 * np.pi * 1.5 * t)
            squeal   = 0.6 * np.sin(2 * np.pi * pitch_wb * t)
            squeal  *= 0.5 + 0.5 * np.sin(2 * np.pi * 0.8 * t)
            audio    = squeal + 0.05 * np.random.randn(len(t))

        elif selected_fault == "normal_engine":
            audio = (0.5 * np.sin(2 * np.pi * 25 * t)
                   + 0.25 * np.sin(2 * np.pi * 50 * t)
                   + 0.12 * np.sin(2 * np.pi * 75 * t)
                   + 0.04 * np.random.randn(len(t)))

        else:  # exhaust_leak
            engine  = 0.2 * np.sin(2 * np.pi * 30 * t)
            puff    = np.zeros_like(t)
            for pt in np.arange(0.05, dur, 0.08):
                idx = int(pt * sr)
                if idx < len(puff):
                    bl = int(0.04 * sr)
                    burst = np.exp(-np.linspace(0, 8, bl)) * 0.5
                    puff[idx:min(idx+bl, len(puff))] += burst[:min(bl, len(puff)-idx)]
            hiss  = 0.2 * np.random.randn(len(t))
            audio = engine + puff + hiss

        # Normalise
        audio = audio / (np.max(np.abs(audio)) + 1e-9)

        # Save to bytes buffer
        buf = io.BytesIO()
        sf.write(buf, audio.astype(np.float32), sr, format='WAV')
        audio_bytes  = buf.getvalue()
        audio_label  = selected_fault

        st.session_state["last_generated_fault"] = selected_fault

        st.audio(audio_bytes, format="audio/wav")
        info = FAULT_INFO[selected_fault]
        st.success(
            f"{info['emoji']} Generated: **{selected_fault.replace('_',' ').title()}** "
            f"sample ({dur}s @ {sr//1000}kHz)"
        )


# ── Tab 3: Quick demo — runs all 5 faults and shows a comparison ──────────────
with tab_demo:
    st.markdown("""
    <div class="info-box">
    🎭 Click below to generate and classify all 5 fault types automatically.
    Good for demonstrating the system at a conference or workshop.
    </div>
    """, unsafe_allow_html=True)

    if st.button("▶ Run Full Demo (all 5 fault types)", use_container_width=True):
        st.markdown("### Demo Results")
        demo_cols = st.columns(5)

        for i, fault_class in enumerate(FAULT_CLASSES):
            with demo_cols[i]:
                info = FAULT_INFO[fault_class]
                # Generate
                sr_d, dur_d = SAMPLE_RATE, 3
                t_d         = np.linspace(0, dur_d, sr_d * dur_d)

                if fault_class == "engine_knock":
                    y_d = (0.3 * np.sin(2 * np.pi * 80 * t_d)
                          + 0.05 * np.random.randn(len(t_d)))
                elif fault_class == "bearing_wear":
                    y_d = 0.4 * np.sin(2 * np.pi * 1200 * t_d) + 0.3 * np.random.randn(len(t_d))
                elif fault_class == "belt_squeal":
                    y_d = 0.6 * np.sin(2 * np.pi * 3200 * t_d)
                elif fault_class == "normal_engine":
                    y_d = (0.5 * np.sin(2 * np.pi * 25 * t_d)
                          + 0.25 * np.sin(2 * np.pi * 50 * t_d))
                else:
                    y_d = 0.2 * np.sin(2 * np.pi * 30 * t_d) + 0.2 * np.random.randn(len(t_d))

                y_d = (y_d / (np.max(np.abs(y_d)) + 1e-9)).astype(np.float32)

                buf_d = io.BytesIO()
                sf.write(buf_d, y_d, sr_d, format='WAV')
                demo_bytes = buf_d.getvalue()

                tmp_path = f"/tmp/demo_{fault_class}.wav"
                sf.write(tmp_path, y_d, sr_d)

                try:
                    classifier_obj = load_classifier()
                    raw_preds_d    = classifier_obj(tmp_path)
                    scores_d       = map_predictions_to_faults(raw_preds_d)
                    pred_fault     = max(scores_d, key=scores_d.get)
                    confidence_d   = scores_d[pred_fault]
                    pred_info      = FAULT_INFO[pred_fault]

                    correct = (pred_fault == fault_class)

                    st.markdown(f"**{info['emoji']} {fault_class.replace('_',' ').title()}**")
                    st.markdown(f"→ {pred_info['emoji']} {pred_fault.replace('_',' ').title()}")
                    st.markdown(f"**{confidence_d*100:.0f}%** {'✅' if correct else '❌'}")
                    st.audio(demo_bytes, format="audio/wav")
                except Exception as e:
                    st.error(f"Error: {e}")


# =============================================================================
# 🔬 ANALYSIS — runs whenever audio_bytes is available
# =============================================================================

if audio_bytes is not None:
    st.markdown("---")
    st.markdown('<p class="section-title">🔬 Step 2 — AI Analysis Results</p>',
                unsafe_allow_html=True)

    with st.spinner("🤖 Analysing audio with AST model..."):
        try:
            y_audio, sr_audio, fault_scores, raw_preds = run_inference(audio_bytes)
        except Exception as e:
            st.error(f"❌ Analysis failed: {e}")
            st.stop()

    # Determine top prediction
    top_fault      = max(fault_scores, key=fault_scores.get)
    top_conf       = fault_scores[top_fault]
    top_info       = FAULT_INFO[top_fault]
    severity       = top_info["severity"]

    # Box style based on severity
    box_class = {"NONE": "normal", "MEDIUM": "warning", "HIGH": "fault"}.get(severity, "fault")
    severity_color = {"NONE": "#2ecc71", "MEDIUM": "#f39c12", "HIGH": "#e74c3c"}.get(severity)

    if using_standin():
        st.warning("Result below comes from the OFFLINE STAND-IN model (MFCC + Random Forest), "
                   "not the Hugging Face AST model.")

    # ── Main Result Box ───────────────────────────────────────────────────────
    # Dashboard (PC view): show everything on one page, then stop the script.
    if view_choice.startswith("📊"):
        _standin = globals().get("using_standin")          # only exists in app_offline.py
        _upload  = globals().get("uploaded_file")
        render_dashboard({
            "y_audio": y_audio, "sr_audio": sr_audio, "fault_scores": fault_scores,
            "raw_preds": raw_preds, "top_fault": top_fault, "top_conf": top_conf,
            "top_info": top_info, "severity": severity, "FAULT_INFO": FAULT_INFO,
            "model_label": ("OFFLINE STAND-IN (not AST)"
                            if (callable(_standin) and _standin()) else "AST (Hugging Face)"),
            "file_name": _upload.name if _upload is not None else "generated test sample",
            "make_waveform_chart": make_waveform_chart,
            "make_spectrogram_chart": make_spectrogram_chart,
            "make_probability_chart": make_probability_chart,
            "make_confidence_gauge": make_confidence_gauge,
        })
        st.stop()

    st.markdown(f"""
    <div class="result-box {box_class}">
      <p style="font-size:3rem;margin:0">{top_info["emoji"]}</p>
      <p class="result-label" style="color:{severity_color}">
        Engine Status: {top_info["status"]}
      </p>
      <p class="result-sublabel">Confidence: {top_conf*100:.1f}%
        &nbsp;|&nbsp; Severity: {severity}
      </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Recommended Action ────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="info-box">
    🔧 <strong>Recommended Action:</strong> {top_info["action"]}
    </div>
    """, unsafe_allow_html=True)

    # ── Metrics Row ───────────────────────────────────────────────────────────
    st.markdown('<p class="section-title">📈 Prediction Metrics</p>', unsafe_allow_html=True)
    mc1, mc2, mc3, mc4 = st.columns(4)

    with mc1:
        st.markdown(f"""
        <div class="metric-card">
          <p class="metric-value">{top_conf*100:.1f}%</p>
          <p class="metric-label">Confidence Score</p>
        </div>""", unsafe_allow_html=True)

    with mc2:
        rank = sorted(fault_scores.values(), reverse=True).index(top_conf) + 1
        st.markdown(f"""
        <div class="metric-card">
          <p class="metric-value">#{rank}</p>
          <p class="metric-label">Rank (of {len(FAULT_CLASSES)} faults)</p>
        </div>""", unsafe_allow_html=True)

    with mc3:
        st.markdown(f"""
        <div class="metric-card">
          <p class="metric-value" style="color:{severity_color}">{severity}</p>
          <p class="metric-label">Fault Severity</p>
        </div>""", unsafe_allow_html=True)

    with mc4:
        margin = top_conf - sorted(fault_scores.values(), reverse=True)[1]
        st.markdown(f"""
        <div class="metric-card">
          <p class="metric-value">{margin*100:.1f}%</p>
          <p class="metric-label">Margin vs #2</p>
        </div>""", unsafe_allow_html=True)

    # ── Audio Visualisation ───────────────────────────────────────────────────
    st.markdown('<p class="section-title">🎵 Audio Visualisation</p>', unsafe_allow_html=True)

    st.plotly_chart(make_waveform_chart(y_audio, sr_audio), use_container_width=True)

    col_spec, col_gauge = st.columns([3, 1])
    with col_spec:
        fig_spec = make_spectrogram_chart(y_audio, sr_audio)
        st.pyplot(fig_spec, use_container_width=True)
        plt.close(fig_spec)
    with col_gauge:
        st.plotly_chart(make_confidence_gauge(top_conf, top_fault), use_container_width=True)

    # ── Probability Chart ─────────────────────────────────────────────────────
    st.markdown('<p class="section-title">📊 Fault Probability Distribution</p>',
                unsafe_allow_html=True)
    st.plotly_chart(make_probability_chart(fault_scores), use_container_width=True)

    # ── Top-3 Predictions ─────────────────────────────────────────────────────
    st.markdown('<p class="section-title">🏆 Top 3 Predictions</p>', unsafe_allow_html=True)
    top3_faults = sorted(fault_scores.items(), key=lambda x: -x[1])[:3]
    medals      = ["🥇", "🥈", "🥉"]
    t3c1, t3c2, t3c3 = st.columns(3)

    for col, (medal, (fault, score)) in zip([t3c1, t3c2, t3c3], zip(medals, top3_faults)):
        with col:
            info_t3 = FAULT_INFO[fault]
            st.markdown(f"""
            <div class="metric-card">
              <p style="font-size:1.5rem;margin:0">{medal} {info_t3["emoji"]}</p>
              <p class="metric-value" style="font-size:1.6rem">{score*100:.1f}%</p>
              <p class="metric-label">{fault.replace("_"," ").title()}</p>
              <p style="font-size:0.78rem;color:{info_t3['color']};margin:4px 0 0">
                Severity: {info_t3["severity"]}
              </p>
            </div>""", unsafe_allow_html=True)

    # ── Step 3: Failure modes, RCA tools, corrective action ───────────────────
    render_rca_sections(top_fault, top_conf)

    # ── Technical Details (expandable) ────────────────────────────────────────
    with st.expander("🔍 Technical Details — Raw Model Output"):
        st.markdown("**Audio Properties:**")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Sample Rate", f"{sr_audio:,} Hz")
        col_b.metric("Duration",    f"{len(y_audio)/sr_audio:.2f} sec")
        col_c.metric("Samples",     f"{len(y_audio):,}")

        st.markdown("**Top AudioSet Labels from AST Model:**")
        for pred in raw_preds[:8]:
            pct = pred["score"] * 100
            bar = "█" * int(pct / 4) + "░" * (25 - int(pct / 4))
            st.text(f"  {pred['label']:40s} [{bar}] {pct:5.1f}%")

        st.markdown("**Mapped Fault Scores:**")
        for fault, score in sorted(fault_scores.items(), key=lambda x: -x[1]):
            st.text(f"  {fault.replace('_',' ').title():25s} {score*100:.2f}%")

    # ── Generate Report Button ────────────────────────────────────────────────
    st.markdown("---")
    if st.button("📋 Generate Inspection Report (Text)", use_container_width=True):
        report = f"""
AUTOMOTIVE FAULT INSPECTION REPORT
====================================
Date/Time      : {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Analysis Method: AI Audio Classification (AST Model)

DIAGNOSIS
---------
Fault Detected : {top_info["status"]}
Severity Level : {severity}
Confidence     : {top_conf*100:.1f}%

FAULT PROBABILITIES
-------------------
{chr(10).join(f"  {f.replace('_',' ').title():25s}: {s*100:.1f}%" for f, s in sorted(fault_scores.items(), key=lambda x: -x[1]))}

RECOMMENDED ACTION
------------------
{top_info["action"]}

{rca_report_text(top_fault)}

TECHNICAL NOTES
---------------
Model         : MIT/ast-finetuned-audioset-10-10-0.4593
Audio SR      : {sr_audio} Hz
Duration      : {len(y_audio)/sr_audio:.2f} seconds
Confidence Gap: {(top_conf - sorted(fault_scores.values(), reverse=True)[1])*100:.1f}% above 2nd prediction

====================================
END OF REPORT
        """
        st.text_area("Inspection Report", report, height=400)
        st.download_button(
            label    = "⬇️ Download Report (.txt)",
            data     = report,
            file_name= "fault_inspection_report.txt",
            mime     = "text/plain"
        )

else:
    # ── Empty state — show instructions ───────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; padding:40px; color:#8b9dae;">
      <p style="font-size:4rem;margin:0">🎤</p>
      <p style="font-size:1.3rem;font-weight:700;color:#e8edf3;margin:12px 0 6px">
        Ready to Analyse
      </p>
      <p>Upload an audio file above, generate a test sample,<br>
         or run the full demo to see the system in action.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<p class="section-title">📚 What each fault sounds like</p>',
                unsafe_allow_html=True)

    for fault_key, info in FAULT_INFO.items():
        st.markdown(f"""
        <div class="fault-card">
          <p class="fault-card-title">{info["emoji"]} {fault_key.replace("_"," ").title()}
            &nbsp;&nbsp;<span style="font-size:0.8rem;color:{info['color']}">
              [{info["severity"]} severity]
            </span>
          </p>
          <p class="fault-card-desc">{info["description"]}</p>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#8b9dae;font-size:0.82rem'>"
    "AutoFault Detector &nbsp;·&nbsp; Powered by Audio Spectrogram Transformer (AST) "
    "&nbsp;·&nbsp; Hugging Face Transformers &nbsp;·&nbsp; Streamlit</p>",
    unsafe_allow_html=True
)
