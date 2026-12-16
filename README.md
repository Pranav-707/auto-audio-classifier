# 🚗 Automotive Audio Fault Classifier
## Complete Beginner's Guide

---

## What Does This Project Do?

Imagine you record the sound of your car engine on your phone.
This AI system listens to that recording and tells you:

> "⚠️ WARNING — I detected **Bearing Wear** with 87% confidence.
> Inspect the wheel bearings immediately."

It works like a digital mechanic's ear — trained on millions of audio samples.

---

## Files in This Project

```
auto_audio_classifier/
├── colab_phase1_audio_classifier.py  ← Run this in Google Colab
├── app.py                             ← Streamlit web app (run locally)
├── requirements.txt                   ← Libraries to install
└── README.md                          ← This file
```

---

## 5 Fault Types It Detects

| Icon | Fault | What It Sounds Like | Severity |
|------|-------|---------------------|----------|
| 🔴 | Engine Knock | Metallic pinging/tapping sound | HIGH |
| 🟠 | Bearing Wear | High-pitched whine or grinding | HIGH |
| 🟡 | Belt Squeal | Loud squealing or screeching | MEDIUM |
| 🟢 | Normal Engine | Smooth, rhythmic rumble | NONE |
| 🔵 | Exhaust Leak | Rhythmic puffing + hissing | MEDIUM |

---

## How to Run — Step by Step

### PHASE 1 — Train & Test Logic (Google Colab)

**No installation needed — runs entirely in the cloud for free.**

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Click **File → New Notebook**
3. Open `colab_phase1_audio_classifier.py` in any text editor
4. Copy each section (separated by `# === CELL N ===` comments) into separate Colab cells
5. Click **Runtime → Change Runtime Type → GPU (T4)** (faster)
6. Click **Runtime → Run All**

**What will happen:**
- 40 synthetic audio files will be generated (8 per fault type)
- The AST model (~300MB) downloads from Hugging Face
- Every sample gets classified and accuracy is calculated
- Charts and spectrograms are displayed

---

### PHASE 2 — Streamlit Web App (Your Laptop)

#### Step 1 — Install Python
Download Anaconda: [anaconda.com](https://www.anaconda.com/download)
(This installs Python and a package manager automatically)

#### Step 2 — Install libraries
Open **Anaconda Prompt** (Windows) or **Terminal** (Mac/Linux) and type:

```bash
pip install streamlit transformers torch torchaudio librosa soundfile numpy matplotlib plotly scikit-learn
```

This downloads all the "toolboxes" the app needs.
**It takes 5–10 minutes on first install.**

#### Step 3 — Run the app
Navigate to the project folder and run:

```bash
cd auto_audio_classifier
streamlit run app.py
```

Your browser will open automatically at **http://localhost:8501** 🎉

---

## Using the App

### Option A — Upload your own recording
1. Record your car/machine sound on your phone
2. Transfer the file to your PC (WhatsApp, email, USB)
3. Click **"Upload Audio File"** in the app
4. Watch the AI analyse it in real-time

### Option B — Generate a test sample (no recording needed!)
1. Click **"Generate Test Sample"** tab
2. Choose a fault type from the dropdown
3. Click **"Generate Audio"**
4. The app instantly creates and classifies a synthetic sample

### Option C — Run Full Demo
1. Click **"Run Demo"** tab
2. Click the button — all 5 faults are generated and classified automatically
3. Great for conference/presentation demos

---

## Understanding the Results

```
Engine Status: FAULT — Bearing Wear

Confidence: 87.3%   ← How sure is the AI? (higher = more confident)
Severity:   HIGH    ← How serious is this fault?
Margin:     23.1%   ← How far ahead of the #2 prediction?
```

**The bar chart** shows probability for each fault type.
The longest bar = the most likely fault.

**The spectrogram** is what the AI actually "sees" — it converts
sound into a colour image and reads it like a photograph.

---

## Deploying for Free (Public URL)

Once your app works locally, deploy it free to Streamlit Cloud:

1. Create a free account at [github.com](https://github.com)
2. Upload your project files to a new repository
3. Go to [share.streamlit.io](https://share.streamlit.io)
4. Connect your GitHub repo → click **Deploy**
5. Get a public URL in ~2 minutes: `yourname-autofault.streamlit.app`

**Total cost: ₹0 / $0 — completely free.**

---

## Common Problems & Fixes

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: librosa` | Run: `pip install librosa soundfile` |
| `RuntimeError: CUDA not available` | That's fine — it just uses CPU, runs a bit slower |
| App opens but model won't load | Wait 60 seconds — it's downloading 300MB |
| Audio file format error | Convert to WAV first using Audacity (free software) |
| `pip` command not found | Open Anaconda Prompt instead of regular Command Prompt |

---

## What Is a "Pre-trained Model"?

Think of it like this:

> You want to hire a sound expert. You have two options:
> 1. Train a child from birth to recognise sounds (takes years, costs millions)
> 2. Hire an expert who **already went to university** — just direct them

A **pre-trained model** is option 2. The model we use
(`MIT/ast-finetuned-audioset-10-10-0.4593`) was trained by MIT on
**2 million YouTube video clips** across 527 sound categories.
We just download it and direct it towards automotive faults.

---

## What Is a "Mel-Spectrogram"?

> A spectrogram is a **photograph of sound**.

- The **horizontal axis** = time (left to right)
- The **vertical axis** = frequency (low pitch at bottom, high at top)
- The **colour** = loudness (bright yellow = loud, dark purple = quiet)

The AI model reads this picture exactly like it would read a photograph —
looking for visual patterns that match each fault type.

---

## Libraries Explained for Beginners

| Library | What It Does | Real-World Analogy |
|---------|-------------|-------------------|
| `librosa` | Reads and analyses audio | Like a sound engineer's toolkit |
| `transformers` | Downloads and runs AI models | Like an AI app store |
| `streamlit` | Creates the web interface | Like a website builder |
| `numpy` | Fast number maths | Like a super-fast calculator |
| `matplotlib` | Draws static charts | Like Excel charts in Python |
| `plotly` | Draws interactive charts | Like Excel charts you can click on |
| `torch` | Powers the AI engine | Like the CPU/GPU of the model |
| `soundfile` | Saves/loads audio files | Like a file manager for audio |
| `scikit-learn` | Measures accuracy | Like a test grader |

---

*Built with ❤️ using Python · Hugging Face Transformers · Streamlit · Librosa*

---

## NEW: Step 3 - Failure Modes, RCA Tools and Corrective Action

After every prediction the app now shows three tabs for the detected fault:

1. **Possible Failure Modes** - the different ways that fault can happen, with cause, effect and risk level.
2. **RCA Tools** - a Fishbone (Ishikawa) diagram, a 5-Why chain, and the 7 basic QC tools
   (Check Sheet, Pareto, Fishbone, Histogram, Scatter Diagram, Control Chart, Stratification)
   with a note on how to use each one on that fault.
3. **Corrective Action** - containment (do now), corrective (fix), preventive (stop recurrence)
   and verification (prove the fix worked).

The same text is added to the downloadable inspection report.

**Files:** `rca_knowledge.py` holds all this content and must stay in the same folder as `app.py`.
`app_offline.py` is a copy of the app that falls back to a small stand-in model if the Hugging Face
model cannot be downloaded (it says so on screen). `.streamlit/config.toml` sets the dark theme.

**Important:** the causes and 5-Why chains are general engineering guidance written as a starting
point. They are hypotheses - confirm them by inspection and follow your own 8D / CAPA process.

---

## NEW: One-page Dashboard (PC view)

In the sidebar, **View mode -> Dashboard (PC view)** (the default) shows the result and all RCA content on one
wide page: verdict + KPI cards + confidence gauge, waveform, spectrogram, probabilities, fishbone diagram,
5-Why, possible failure modes, corrective action and the 7 QC tools. **Detailed (scroll + tabs)** is the
longer page from before. The dashboard has a "Download report (.txt)" button.

Made for a 1920 x 1080 screen. At 100% zoom it scrolls about 1.7 screens; press Ctrl and minus in the
browser (to about 67%) and collapse the sidebar to see more at once.

Files: `dashboard.py` (layout) needs `rca_knowledge.py` in the same folder as `app.py`.

Known limitation: the example sounds made by the built-in generators for "bearing wear" and "belt squeal"
sweep widely in pitch (a maths slip in the generator), so they are not realistic. Use real recordings
for any accuracy claim.
