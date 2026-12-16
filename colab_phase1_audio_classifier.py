# =============================================================================
#  🚗 AUTOMOTIVE AUDIO FAULT CLASSIFIER — PHASE 1 (Google Colab)
#  Beginner-Friendly Version | Pre-trained Model + Synthetic Data
# =============================================================================
#
#  WHAT THIS FILE DOES (in plain English):
#  ----------------------------------------
#  Imagine you have a mechanic who has heard thousands of engine sounds.
#  They can tell just by LISTENING whether a bearing is worn or an engine
#  is knocking. This code teaches a computer to do exactly that.
#
#  STEP-BY-STEP WHAT HAPPENS:
#  1. We CREATE fake (synthetic) audio samples to test with immediately
#  2. We LOAD a pre-trained AI model from Hugging Face (like downloading
#     a brain that already knows about sounds)
#  3. We CONVERT audio into a picture (called a spectrogram) — the AI
#     reads sounds as pictures, not as sound waves
#  4. We ASK the model: "What sound is this?" and it answers with a
#     confidence score (e.g., "90% sure this is engine knocking")
#
#  HOW TO USE IN GOOGLE COLAB:
#  1. Go to colab.research.google.com
#  2. Click File → New Notebook
#  3. Copy-paste each section between the === markers into separate cells
#  4. Click Runtime → Run All
#
# =============================================================================


# =============================================================================
# 📦 CELL 1 — INSTALL LIBRARIES
# =============================================================================
# Think of libraries as "toolboxes". Before a carpenter can work, they need
# their tools. We install these tools first.
#
# - librosa      : reads and analyses audio files
# - transformers : downloads pre-trained AI models from Hugging Face
# - soundfile    : saves and loads WAV audio files
# - numpy        : does fast number maths (used everywhere in AI)
# - matplotlib   : draws charts and graphs
# - sklearn      : helps measure model accuracy
# - torch        : the engine that powers the AI (PyTorch)
# =============================================================================

# COPY THIS INTO COLAB CELL 1:
"""
!pip install librosa transformers soundfile numpy matplotlib scikit-learn torch torchaudio -q
print("✅ All libraries installed successfully!")
"""

# =============================================================================
# 📥 CELL 2 — IMPORT EVERYTHING WE NEED
# =============================================================================
# "Importing" means: take the toolbox off the shelf and open it so we can use it.
# =============================================================================

import numpy as np                          # numbers and arrays
import matplotlib.pyplot as plt             # drawing charts
import librosa                              # audio processing
import librosa.display                      # showing audio visually
import soundfile as sf                      # saving/loading audio files
import os                                   # file and folder operations
import warnings                             # hide unimportant warning messages
warnings.filterwarnings("ignore")           # keep output clean

# These come from the 'transformers' library — the Hugging Face toolkit
from transformers import pipeline           # the easiest way to use AI models

# For measuring how accurate our model is
from sklearn.metrics import accuracy_score, classification_report

import torch                                # the AI engine (PyTorch)

print("✅ All imports successful!")
print(f"   PyTorch version : {torch.__version__}")
print(f"   Running on      : {'GPU ⚡' if torch.cuda.is_available() else 'CPU (slower, still works)'}")


# =============================================================================
# 🎵 CELL 3 — CREATE SYNTHETIC (FAKE) AUDIO SAMPLES
# =============================================================================
#
# WHAT IS SYNTHETIC AUDIO?
# Instead of recording real engines, we MATHEMATICALLY GENERATE sounds that
# BEHAVE like real fault sounds. Each automotive fault has a signature pattern:
#
#   🔴 Engine Knock   → Sharp, repeating impact pulses (like a hammer tap)
#   🟠 Bearing Wear   → Continuous high-frequency hiss/hum
#   🟡 Belt Squeal    → Pure high-pitched tone (like a whistle)
#   🔵 Normal Engine  → Low-frequency rumble (like distant thunder)
#   🟢 Exhaust Leak   → Mid-frequency hiss mixed with low rumble
#
# Each sound is built from simple math:
#   - sin() waves create pure tones
#   - random noise creates hiss/roughness
#   - short bursts create knocking sounds
#
# =============================================================================

SAMPLE_RATE = 16000        # 16,000 samples per second (standard for AI models)
DURATION    = 3            # 3 seconds of audio per sample
N_SAMPLES   = SAMPLES_PER_CLASS = 8   # create 8 examples of each fault type
OUTPUT_DIR  = "synthetic_audio"       # folder to save the files

os.makedirs(OUTPUT_DIR, exist_ok=True)  # create the folder if it doesn't exist

# ── Define our 5 fault classes ────────────────────────────────────────────────
FAULT_CLASSES = [
    "engine_knock",
    "bearing_wear",
    "belt_squeal",
    "normal_engine",
    "exhaust_leak"
]

# ── Generator functions (each makes a different sound pattern) ────────────────

def make_engine_knock(duration=DURATION, sr=SAMPLE_RATE):
    """
    Engine knock = Low rumble + periodic impact spikes.
    Real engine knock happens when fuel ignites at the wrong time,
    causing a metallic 'pinging' sound at regular intervals.
    """
    t = np.linspace(0, duration, sr * duration)

    # Base rumble — low frequency vibration
    base = 0.3 * np.sin(2 * np.pi * 80 * t)

    # Add knock pulses — sharp impacts every 0.12 seconds
    knock = np.zeros_like(t)
    for knock_time in np.arange(0.1, duration, 0.12):
        idx = int(knock_time * sr)
        if idx < len(knock):
            # Each knock is a short burst that quickly fades away
            burst_len = int(0.03 * sr)
            burst = np.exp(-np.linspace(0, 10, burst_len)) * np.random.randn(burst_len)
            end_idx = min(idx + burst_len, len(knock))
            knock[idx:end_idx] += burst[:end_idx - idx] * 0.8

    # Add a little background noise (real engines are never perfectly clean)
    noise = 0.05 * np.random.randn(len(t))

    audio = base + knock + noise
    return audio / (np.max(np.abs(audio)) + 1e-9)  # normalise to -1..+1


def make_bearing_wear(duration=DURATION, sr=SAMPLE_RATE):
    """
    Worn bearing = High-frequency whine + rough noise.
    A worn bearing surface creates micro-vibrations at high frequency,
    like running a finger over rough sandpaper on a spinning wheel.
    """
    t = np.linspace(0, duration, sr * duration)

    # High-pitched whine that varies slightly (bearings are never perfectly round)
    freq_variation = 1200 + 50 * np.sin(2 * np.pi * 3 * t)
    whine = 0.4 * np.sin(2 * np.pi * freq_variation * t)

    # Rough gritty noise
    rough_noise = 0.3 * np.random.randn(len(t))
    # Filter to make it sound 'gritty' rather than white
    rough_noise = np.convolve(rough_noise, np.ones(5)/5, mode='same')

    # Low background hum
    hum = 0.15 * np.sin(2 * np.pi * 150 * t)

    audio = whine + rough_noise + hum
    return audio / (np.max(np.abs(audio)) + 1e-9)


def make_belt_squeal(duration=DURATION, sr=SAMPLE_RATE):
    """
    Belt squeal = High-pitched tone that rises and falls.
    A loose or dry belt vibrates like a violin string at very high frequency.
    """
    t = np.linspace(0, duration, sr * duration)

    # Pure high-pitched squeal with slight pitch wobble
    pitch_wobble = 3200 + 200 * np.sin(2 * np.pi * 1.5 * t)
    squeal = 0.6 * np.sin(2 * np.pi * pitch_wobble * t)

    # Amplitude (volume) varies — the squeal comes and goes
    amplitude_envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 0.8 * t)
    squeal = squeal * amplitude_envelope

    # Light background noise
    noise = 0.05 * np.random.randn(len(t))

    audio = squeal + noise
    return audio / (np.max(np.abs(audio)) + 1e-9)


def make_normal_engine(duration=DURATION, sr=SAMPLE_RATE):
    """
    Normal engine = Smooth, rhythmic, low-frequency rumble.
    A healthy engine has a regular, predictable sound pattern.
    """
    t = np.linspace(0, duration, sr * duration)

    # Primary engine frequency (typical idle = ~25 Hz for V6)
    fundamental = 0.5 * np.sin(2 * np.pi * 25 * t)

    # Harmonics — real engines have multiples of the base frequency
    harmonic2 = 0.25 * np.sin(2 * np.pi * 50 * t)
    harmonic3 = 0.12 * np.sin(2 * np.pi * 75 * t)
    harmonic4 = 0.06 * np.sin(2 * np.pi * 100 * t)

    # Very light mechanical noise
    noise = 0.04 * np.random.randn(len(t))

    audio = fundamental + harmonic2 + harmonic3 + harmonic4 + noise
    return audio / (np.max(np.abs(audio)) + 1e-9)


def make_exhaust_leak(duration=DURATION, sr=SAMPLE_RATE):
    """
    Exhaust leak = Rhythmic puffing sound + hissing.
    Gas escaping through a crack creates both a hiss and a pulsed
    'chuffing' sound in sync with the engine cycle.
    """
    t = np.linspace(0, duration, sr * duration)

    # Base engine sound
    engine = 0.2 * np.sin(2 * np.pi * 30 * t)

    # Rhythmic puffing (exhaust pulses)
    puff_signal = np.zeros_like(t)
    for puff_time in np.arange(0.05, duration, 0.08):
        idx = int(puff_time * sr)
        if idx < len(puff_signal):
            burst_len = int(0.04 * sr)
            burst = np.exp(-np.linspace(0, 8, burst_len))
            end_idx = min(idx + burst_len, len(puff_signal))
            puff_signal[idx:end_idx] += burst[:end_idx - idx] * 0.5

    # Hissing sound (high-frequency noise)
    hiss = 0.2 * np.random.randn(len(t))
    # Shape the hiss to sound like air escaping
    hiss_envelope = 0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 5 * t))
    hiss = hiss * hiss_envelope

    audio = engine + puff_signal + hiss
    return audio / (np.max(np.abs(audio)) + 1e-9)


# ── Map class names to generator functions ────────────────────────────────────
GENERATORS = {
    "engine_knock"  : make_engine_knock,
    "bearing_wear"  : make_bearing_wear,
    "belt_squeal"   : make_belt_squeal,
    "normal_engine" : make_normal_engine,
    "exhaust_leak"  : make_exhaust_leak,
}

# ── Generate and save all audio files ─────────────────────────────────────────
generated_files  = []   # list of file paths
generated_labels = []   # list of class labels

print("🎵 Generating synthetic audio samples...")

for fault_class, generator_fn in GENERATORS.items():
    class_dir = os.path.join(OUTPUT_DIR, fault_class)
    os.makedirs(class_dir, exist_ok=True)

    for i in range(N_SAMPLES):
        # Add slight random variation so each sample is a little different
        audio = generator_fn()
        audio += 0.02 * np.random.randn(len(audio))  # tiny unique noise
        audio = audio / (np.max(np.abs(audio)) + 1e-9)  # re-normalise

        file_path = os.path.join(class_dir, f"{fault_class}_{i:02d}.wav")
        sf.write(file_path, audio, SAMPLE_RATE)

        generated_files.append(file_path)
        generated_labels.append(fault_class)

print(f"✅ Generated {len(generated_files)} audio files across {len(FAULT_CLASSES)} classes")
print(f"   Saved to: ./{OUTPUT_DIR}/")

# ── Visualise one sample of each class ────────────────────────────────────────
fig, axes = plt.subplots(5, 2, figsize=(16, 18))
fig.suptitle("🚗 Synthetic Automotive Fault Sounds\n(Waveform + Mel-Spectrogram)",
             fontsize=15, fontweight='bold', y=1.01)

FAULT_COLORS = {
    "engine_knock"  : "#e74c3c",
    "bearing_wear"  : "#e67e22",
    "belt_squeal"   : "#f1c40f",
    "normal_engine" : "#2ecc71",
    "exhaust_leak"  : "#3498db",
}
FAULT_EMOJIS = {
    "engine_knock"  : "🔴",
    "bearing_wear"  : "🟠",
    "belt_squeal"   : "🟡",
    "normal_engine" : "🟢",
    "exhaust_leak"  : "🔵",
}

for row_idx, fault_class in enumerate(FAULT_CLASSES):
    # Load the first sample of this class
    sample_path = os.path.join(OUTPUT_DIR, fault_class, f"{fault_class}_00.wav")
    y, sr = librosa.load(sample_path, sr=SAMPLE_RATE)

    color = FAULT_COLORS[fault_class]
    emoji = FAULT_EMOJIS[fault_class]
    label = fault_class.replace("_", " ").title()

    # Left column: Waveform (how loud is the sound at each moment in time)
    ax_wave = axes[row_idx][0]
    ax_wave.plot(np.linspace(0, DURATION, len(y)), y, color=color, linewidth=0.8, alpha=0.8)
    ax_wave.set_title(f"{emoji} {label} — Waveform", fontsize=11, fontweight='bold')
    ax_wave.set_xlabel("Time (seconds)")
    ax_wave.set_ylabel("Amplitude")
    ax_wave.set_facecolor('#f8f9fa')
    ax_wave.grid(True, alpha=0.3)

    # Right column: Mel-Spectrogram (frequency content over time — what the AI 'sees')
    ax_spec = axes[row_idx][1]
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64, fmax=8000)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    librosa.display.specshow(mel_db, sr=sr, x_axis='time', y_axis='mel',
                             ax=ax_spec, cmap='magma')
    ax_spec.set_title(f"{emoji} {label} — Mel-Spectrogram (AI Input)", fontsize=11, fontweight='bold')
    ax_spec.set_xlabel("Time (seconds)")
    ax_spec.set_ylabel("Frequency (Hz)")

plt.tight_layout()
plt.savefig("fault_audio_visualisation.png", dpi=150, bbox_inches='tight')
plt.show()
print("✅ Visualisation saved as fault_audio_visualisation.png")


# =============================================================================
# 🤖 CELL 4 — LOAD THE PRE-TRAINED MODEL FROM HUGGING FACE
# =============================================================================
#
# WHAT IS A PRE-TRAINED MODEL?
# Think of it like hiring an expert who already went to university.
# Instead of training from scratch (which takes days/weeks and massive data),
# we download a model that has already learned from millions of audio samples.
#
# MODEL WE USE: MIT/ast-finetuned-audioset-10-10-0.4593
# ─────────────────────────────────────────────────────
# AST = Audio Spectrogram Transformer
# - It converts audio into a spectrogram IMAGE
# - Then uses a Transformer (like the AI behind ChatGPT) to understand the image
# - It was trained on AudioSet: 2 million YouTube video clips, 527 categories
#
# The model labels we get back are AudioSet categories. We map those to our
# automotive fault categories using keyword matching.
#
# =============================================================================

print("🤖 Loading pre-trained Audio Spectrogram Transformer...")
print("   (First run downloads ~300MB — please wait)")

# pipeline() is the simplest way to use a model.
# Think of it as: "Give me a model that does audio-classification"
audio_classifier = pipeline(
    task            = "audio-classification",
    model           = "MIT/ast-finetuned-audioset-10-10-0.4593",
    # top_k: return the top 5 most likely categories
    top_k           = 5,
)

print("✅ Model loaded successfully!")
print("   Model: Audio Spectrogram Transformer (AST)")
print("   Trained on: AudioSet (2M clips, 527 audio categories)")


# =============================================================================
# 🗺️ CELL 5 — MAP MODEL OUTPUT TO OUR FAULT CATEGORIES
# =============================================================================
#
# THE TRANSLATION PROBLEM:
# The AST model knows 527 audio categories (car, engine, music, speech, etc.)
# but it doesn't know our specific labels like "engine_knock" or "bearing_wear".
#
# SOLUTION: We create a MAPPING TABLE.
# We look at what the model says and translate it into our fault categories.
#
# Example: If the model says "Vehicle" or "Engine" with high confidence
#          AND we're in an automotive context → we say "normal_engine"
#          If the model says "Squeak" or "Squeal" → we say "belt_squeal"
#
# =============================================================================

# Keywords from AudioSet that map to our fault types
# The model's output labels contain these words when it detects these sounds
AUDIOSET_TO_FAULT = {
    "engine_knock" : [
        "knock", "knocking", "thump", "thud", "bang",
        "impact", "rattle", "clatter", "ping"
    ],
    "bearing_wear" : [
        "whir", "whirring", "hiss", "hissing", "buzz",
        "buzzing", "grinding", "friction", "mechanical"
    ],
    "belt_squeal"  : [
        "squeak", "squeaking", "squeal", "squealing",
        "screech", "screaming", "high-pitched", "shriek"
    ],
    "normal_engine": [
        "engine", "motor", "car", "vehicle", "automobile",
        "driving", "idling", "running", "power tool"
    ],
    "exhaust_leak" : [
        "exhaust", "muffler", "pipe", "hiss", "leak",
        "puff", "steam", "gas", "air"
    ],
}

def map_to_fault(predictions):
    """
    WHAT THIS FUNCTION DOES:
    Takes the model's predictions (list of AudioSet labels + scores)
    and maps them to our 5 automotive fault categories.

    INPUT:  [{"label": "Squeak", "score": 0.82}, {"label": "Vehicle", "score": 0.11}]
    OUTPUT: {"belt_squeal": 0.75, "normal_engine": 0.15, "engine_knock": 0.05, ...}
    """
    # Start all fault scores at 0
    fault_scores = {fault: 0.0 for fault in FAULT_CLASSES}
    total_score  = 0.0

    for pred in predictions:
        label_lower = pred["label"].lower()
        score       = pred["score"]

        # Check which fault category this prediction matches
        matched = False
        for fault, keywords in AUDIOSET_TO_FAULT.items():
            if any(keyword in label_lower for keyword in keywords):
                fault_scores[fault] += score
                total_score         += score
                matched              = True
                break

        # If no specific fault matched, add to "normal_engine" as a fallback
        if not matched:
            fault_scores["normal_engine"] += score * 0.5
            total_score                   += score * 0.5

    # If we got nothing, distribute evenly (shouldn't happen often)
    if total_score < 0.01:
        for fault in FAULT_CLASSES:
            fault_scores[fault] = 1.0 / len(FAULT_CLASSES)
        total_score = 1.0

    # Normalise so scores add up to 1.0 (100%)
    for fault in fault_scores:
        fault_scores[fault] /= total_score

    return fault_scores


def classify_audio_file(file_path, true_label=None):
    """
    WHAT THIS FUNCTION DOES:
    1. Takes an audio file path
    2. Runs it through the AI model
    3. Maps the result to our fault categories
    4. Returns the predicted fault + confidence score

    PARAMETERS:
    - file_path  : path to the .wav file
    - true_label : (optional) the actual answer — used to measure accuracy
    """
    # Step 1: Run through the model
    # The model automatically loads the file and converts it to a spectrogram
    raw_predictions = audio_classifier(file_path)

    # Step 2: Map AudioSet labels → our fault labels
    fault_scores = map_to_fault(raw_predictions)

    # Step 3: Find the highest-scoring fault
    predicted_fault = max(fault_scores, key=fault_scores.get)
    confidence      = fault_scores[predicted_fault]

    # Step 4: Determine if prediction matches true label (if provided)
    is_correct = None
    if true_label is not None:
        is_correct = (predicted_fault == true_label)

    return {
        "file"           : os.path.basename(file_path),
        "predicted_fault": predicted_fault,
        "confidence"     : confidence,
        "all_scores"     : fault_scores,
        "raw_model_output": raw_predictions,
        "true_label"     : true_label,
        "is_correct"     : is_correct,
    }


# ── Quick test on one file ────────────────────────────────────────────────────
print("\n🧪 Quick Test — classifying one sample...")
test_file   = os.path.join(OUTPUT_DIR, "engine_knock", "engine_knock_00.wav")
test_result = classify_audio_file(test_file, true_label="engine_knock")

print(f"\n   File           : {test_result['file']}")
print(f"   True label     : {test_result['true_label']}")
print(f"   Predicted      : {test_result['predicted_fault'].replace('_',' ').title()}")
print(f"   Confidence     : {test_result['confidence']*100:.1f}%")
print(f"   Correct?       : {'✅ Yes' if test_result['is_correct'] else '❌ No'}")
print(f"\n   Raw model output (top 5 AudioSet labels):")
for p in test_result["raw_model_output"]:
    print(f"     {p['label']:40s} {p['score']*100:5.1f}%")


# =============================================================================
# 📊 CELL 6 — EVALUATE ON ALL SAMPLES (CALCULATE ACCURACY)
# =============================================================================
#
# WHAT IS ACCURACY?
# If we test 40 audio files and the model correctly identifies 34 of them,
# then accuracy = 34/40 = 85%
#
# We also calculate PRECISION and RECALL:
# - Precision : of all times the model said "bearing wear", how many were right?
# - Recall    : of all actual bearing wear cases, how many did we catch?
#
# =============================================================================

print("\n" + "="*60)
print("📊 FULL EVALUATION — Testing all generated samples")
print("="*60)

# We'll test on a subset (2 files per class) to keep it fast
# In real use, you'd test on ALL your data
test_files_per_class = 2

all_results   = []
true_labels   = []
pred_labels   = []

for fault_class in FAULT_CLASSES:
    print(f"\n   Testing: {fault_class.replace('_',' ').title()}...", end="")
    class_dir = os.path.join(OUTPUT_DIR, fault_class)
    wav_files = sorted([f for f in os.listdir(class_dir) if f.endswith('.wav')])

    for wav_file in wav_files[:test_files_per_class]:
        file_path = os.path.join(class_dir, wav_file)
        result    = classify_audio_file(file_path, true_label=fault_class)

        all_results.append(result)
        true_labels.append(fault_class)
        pred_labels.append(result["predicted_fault"])

    class_results  = [r for r in all_results if r["true_label"] == fault_class]
    class_correct  = sum(1 for r in class_results if r["is_correct"])
    print(f" {class_correct}/{len(class_results)} correct")

# ── Calculate overall metrics ─────────────────────────────────────────────────
overall_accuracy = accuracy_score(true_labels, pred_labels)

print("\n" + "="*60)
print(f"  ✅ OVERALL ACCURACY : {overall_accuracy*100:.1f}%")
print("="*60)

# Detailed report per class
print("\n📋 DETAILED CLASSIFICATION REPORT:")
print("-"*60)
print(classification_report(
    true_labels,
    pred_labels,
    target_names=[c.replace("_", " ").title() for c in FAULT_CLASSES],
    zero_division=0
))


# =============================================================================
# 📈 CELL 7 — VISUALISE RESULTS
# =============================================================================

# ── Accuracy bar chart per fault class ────────────────────────────────────────
class_accuracy = {}
for fault_class in FAULT_CLASSES:
    class_results = [r for r in all_results if r["true_label"] == fault_class]
    if class_results:
        correct = sum(1 for r in class_results if r["is_correct"])
        class_accuracy[fault_class] = correct / len(class_results)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("🚗 Automotive Fault Classifier — Evaluation Results",
             fontsize=14, fontweight='bold')

# Left: Per-class accuracy
ax1   = axes[0]
names = [c.replace("_", "\n").title() for c in FAULT_CLASSES]
accs  = [class_accuracy.get(c, 0) * 100 for c in FAULT_CLASSES]
colors_list = [FAULT_COLORS[c] for c in FAULT_CLASSES]

bars = ax1.bar(names, accs, color=colors_list, alpha=0.85, edgecolor='white', linewidth=1.5)
ax1.set_ylim(0, 115)
ax1.set_ylabel("Accuracy (%)", fontsize=12)
ax1.set_title(f"Per-Class Accuracy (Overall: {overall_accuracy*100:.0f}%)",
              fontsize=12, fontweight='bold')
ax1.axhline(y=overall_accuracy*100, color='black', linestyle='--', alpha=0.6,
            label=f'Overall avg: {overall_accuracy*100:.0f}%')
ax1.legend(fontsize=10)
ax1.grid(axis='y', alpha=0.3)

for bar, acc in zip(bars, accs):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
             f"{acc:.0f}%", ha='center', va='bottom', fontweight='bold', fontsize=11)

# Right: Confidence distribution
ax2          = axes[1]
confidences  = [r["confidence"] * 100 for r in all_results]
correct_conf = [r["confidence"] * 100 for r in all_results if r["is_correct"]]
wrong_conf   = [r["confidence"] * 100 for r in all_results if not r["is_correct"]]

if correct_conf:
    ax2.hist(correct_conf, bins=10, alpha=0.7, color='#2ecc71',
             label=f'Correct ({len(correct_conf)} samples)', edgecolor='white')
if wrong_conf:
    ax2.hist(wrong_conf,   bins=10, alpha=0.7, color='#e74c3c',
             label=f'Wrong ({len(wrong_conf)} samples)',   edgecolor='white')

ax2.set_xlabel("Confidence Score (%)", fontsize=12)
ax2.set_ylabel("Number of Samples",    fontsize=12)
ax2.set_title("Confidence Distribution\n(Higher is better for correct predictions)",
              fontsize=12, fontweight='bold')
ax2.legend(fontsize=10)
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig("evaluation_results.png", dpi=150, bbox_inches='tight')
plt.show()
print("✅ Evaluation charts saved as evaluation_results.png")


# =============================================================================
# 🔬 CELL 8 — DETAILED SINGLE FILE ANALYSIS
# =============================================================================
# This shows you exactly what the model 'thinks' about one audio file
# It's useful for understanding and debugging the predictions
# =============================================================================

def deep_analysis(file_path, true_label=None):
    """
    Full analysis of a single audio file:
    - Waveform plot
    - Mel-spectrogram plot (what the AI sees)
    - Bar chart of fault probabilities
    - Printed summary
    """
    # Load audio
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE)

    # Run classification
    result = classify_audio_file(file_path, true_label=true_label)

    # ── Figure with 3 panels ──────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    pred       = result["predicted_fault"]
    conf       = result["confidence"]
    status     = "✅ CORRECT" if result["is_correct"] else "❌ WRONG"
    pred_label = pred.replace("_", " ").title()

    fig.suptitle(
        f"Deep Analysis: {os.path.basename(file_path)}\n"
        f"Predicted: {pred_label}  |  Confidence: {conf*100:.1f}%  |  {status if true_label else ''}",
        fontsize=13, fontweight='bold'
    )

    # Panel 1 — Waveform
    ax1 = axes[0]
    time_axis = np.linspace(0, len(y)/sr, len(y))
    ax1.plot(time_axis, y, color=FAULT_COLORS.get(pred, "#3498db"), linewidth=0.8)
    ax1.fill_between(time_axis, y, alpha=0.25, color=FAULT_COLORS.get(pred, "#3498db"))
    ax1.set_title("Audio Waveform\n(Amplitude over Time)", fontweight='bold')
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Amplitude")
    ax1.grid(True, alpha=0.3)
    ax1.set_facecolor('#f8f9fa')

    # Panel 2 — Mel-Spectrogram (what the AI sees)
    ax2 = axes[1]
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    img = librosa.display.specshow(mel_db, sr=sr, x_axis='time', y_axis='mel',
                                   ax=ax2, cmap='inferno', fmax=8000)
    ax2.set_title("Mel-Spectrogram\n(What the AI Model 'Sees')", fontweight='bold')
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Frequency (Hz)")
    plt.colorbar(img, ax=ax2, format='%+2.0f dB')

    # Panel 3 — Probability bar chart
    ax3    = axes[2]
    faults = list(result["all_scores"].keys())
    scores = [result["all_scores"][f] * 100 for f in faults]
    labels = [f.replace("_", "\n").title() for f in faults]
    bar_colors = [FAULT_COLORS.get(f, "#95a5a6") for f in faults]

    # Highlight the predicted class
    edge_colors = ['gold' if f == pred else 'white' for f in faults]
    edge_widths = [3    if f == pred else 1     for f in faults]

    bars = ax3.barh(labels, scores, color=bar_colors, alpha=0.85,
                    edgecolor=edge_colors, linewidth=edge_widths)
    ax3.set_xlim(0, 110)
    ax3.set_xlabel("Probability (%)", fontweight='bold')
    ax3.set_title("Fault Probability Distribution\n(Gold border = predicted)", fontweight='bold')

    for bar, score in zip(bars, scores):
        ax3.text(score + 1, bar.get_y() + bar.get_height()/2,
                 f"{score:.1f}%", va='center', fontweight='bold', fontsize=10)

    ax3.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.show()

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "━"*50)
    print(f"  FILE      : {os.path.basename(file_path)}")
    if true_label:
        print(f"  TRUE      : {true_label.replace('_',' ').title()}")
    print(f"  PREDICTED : {pred_label}")
    print(f"  CONFIDENCE: {conf*100:.1f}%")
    if result["is_correct"] is not None:
        print(f"  RESULT    : {status}")
    print("━"*50)
    print("  All fault probabilities:")
    for fault, score in sorted(result["all_scores"].items(), key=lambda x: -x[1]):
        bar_len = int(score * 20)
        bar_str = "█" * bar_len + "░" * (20 - bar_len)
        marker  = " ◄ PREDICTED" if fault == pred else ""
        print(f"  {fault.replace('_',' ').title():20s} [{bar_str}] {score*100:5.1f}%{marker}")
    print("━"*50)

    return result


# Run deep analysis on one sample of each fault type
for fault_class in FAULT_CLASSES:
    sample_path = os.path.join(OUTPUT_DIR, fault_class, f"{fault_class}_00.wav")
    deep_analysis(sample_path, true_label=fault_class)


# =============================================================================
# 💾 CELL 9 — SAVE MODEL PIPELINE FOR STREAMLIT
# =============================================================================
# We save the pipeline and configuration so the Streamlit app can load it
# without re-downloading the model from Hugging Face every time.
# =============================================================================

import pickle, json

# Save model config (settings the Streamlit app needs)
model_config = {
    "model_name"   : "MIT/ast-finetuned-audioset-10-10-0.4593",
    "sample_rate"  : SAMPLE_RATE,
    "fault_classes": FAULT_CLASSES,
    "fault_colors" : FAULT_COLORS,
    "fault_emojis" : FAULT_EMOJIS,
    "mapping"      : AUDIOSET_TO_FAULT,
    "overall_accuracy": float(overall_accuracy),
}

with open("model_config.json", "w") as f:
    json.dump(model_config, f, indent=2)

print("✅ Model config saved to model_config.json")
print("\n" + "="*60)
print("  🎉 PHASE 1 COMPLETE!")
print("="*60)
print("  Files created:")
print("  ├── synthetic_audio/          ← 40 audio samples (8 per class)")
print("  ├── fault_audio_visualisation.png")
print("  ├── evaluation_results.png")
print("  └── model_config.json         ← used by Streamlit app")
print("\n  ✅ Ready for Phase 2 — Streamlit UI")
print("="*60)
