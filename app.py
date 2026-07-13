"""
Emotion Detection from Text — Single-file Streamlit App
=========================================================
A complete NLP + Deep Learning project in ONE file.

Pipeline implemented end-to-end in this script:
  1. Data loading (emotions.csv -> columns: text, label) from a HARDCODED path below
  2. Text preprocessing (lowercasing, punctuation/number removal, whitespace cleanup)
  3. Tokenization + sequence padding (Keras Tokenizer)
  4. Word Embeddings (trainable Embedding layer)
  5. Sequence model: Embedding -> Bidirectional LSTM -> Dense (softmax, 6 classes)
  6. Training with train/validation split, early stopping
  7. Model + tokenizer are saved to disk after training, and auto-loaded on every
     future app start — so training only happens ONCE (the first time you run it).
  8. Inference UI: type a sentence -> get predicted emotion + confidence scores

Labels (dair-ai "emotion" dataset convention, verified against emotions.csv):
  0 = sadness, 1 = joy, 2 = love, 3 = anger, 4 = fear, 5 = surprise

Run with:
    streamlit run app.py

HOW THIS WORKS FOR YOU:
  - Set CSV_PATH below to point at your dataset (default: "emotions.csv" in the
    same folder as this file).
  - The FIRST time you launch the app, it will automatically train the model
    (you'll see a one-time progress spinner) and save it to disk.
  - Every time AFTER that, it loads the saved model instantly — no upload
    button, no training button. You just type a sentence and get the emotion.
  - To force a full retrain (e.g. after changing the dataset), delete the
    generated files: emotion_lstm_model.h5, tokenizer.pkl, meta.pkl
"""

import os
import re
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Bidirectional, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

# --------------------------------------------------------------------------------------
# ====================  EDIT THESE IF NEEDED  ====================
CSV_PATH = r"C:\RNN MODEL\ONE TO ONE\emotions.csv"      # <-- path to your dataset (text,label columns)
SAMPLE_SIZE = 12000             # balanced rows used for training (set None for full 400k+ dataset)
EPOCHS = 6
BATCH_SIZE = 64
VOCAB_SIZE = 15000
# ==================================================================

LABEL_MAP = {0: "Sad", 1: "Happy", 2: "Love", 3: "Angry", 4: "Fear", 5: "Surprise"}
NUM_CLASSES = len(LABEL_MAP)
EMOJI_MAP = {0: "😢", 1: "😄", 2: "❤️", 3: "😠", 4: "😨", 5: "😲"}
COLOR_MAP = {0: "#4C6EF5", 1: "#F2C94C", 2: "#EB5757", 3: "#EB4034", 4: "#9B51E0", 5: "#27AE60"}

MODEL_PATH = "emotion_lstm_model.h5"
TOKENIZER_PATH = "tokenizer.pkl"
META_PATH = "meta.pkl"

MAX_SEQ_LEN = 40
EMBEDDING_DIM = 100

st.set_page_config(page_title="Emotion Detection from Text", page_icon="🎭", layout="centered")


# --------------------------------------------------------------------------------------
# TEXT PREPROCESSING
# --------------------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/digits/extra whitespace."""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def infer_text_label_columns(df):
    normalized = {col: col.strip().lower() for col in df.columns}
    if "text" in normalized.values() and "label" in normalized.values():
        return df

    text_names = {"text", "sentence", "review", "content", "message", "phrase", "utterance"}
    label_names = {"label", "emotion", "sentiment", "target", "category", "class", "emotion_label"}

    text_col = next((col for col, norm in normalized.items() if norm in text_names), None)
    label_col = next((col for col, norm in normalized.items() if norm in label_names), None)
    if text_col and label_col:
        return df.rename(columns={text_col: "text", label_col: "label"})

    if df.shape[1] == 2:
        first, second = df.columns[:2]
        second_is_numeric = df[second].dropna().astype(str).str.match(r"^\s*\d+\s*$").all()
        first_is_numeric = df[first].dropna().astype(str).str.match(r"^\s*\d+\s*$").all()
        if second_is_numeric:
            return df.rename(columns={first: "text", second: "label"})
        if first_is_numeric:
            return df.rename(columns={second: "text", first: "label"})

    return df


def load_and_clean_data(csv_path, sample_size=None):
    df = pd.read_csv(csv_path, dtype=str, encoding="utf-8-sig", on_bad_lines="skip")
    df.columns = df.columns.str.strip().str.lower()
    print("Loading:", csv_path)
    print("Columns:", df.columns.tolist())

    df = infer_text_label_columns(df)
    if "text" not in df.columns or "label" not in df.columns:
        raise Exception(
            f"Dataset must contain 'text' and 'label' columns after normalization. Found: {df.columns.tolist()}"
        )

    df = df[["text", "label"]].copy()
    df.dropna(subset=["text", "label"], inplace=True)
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df.dropna(subset=["label"], inplace=True)
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin(LABEL_MAP.keys())]

    if sample_size and sample_size < len(df):
        per_class = max(1, sample_size // NUM_CLASSES)
        parts = []
        for _, group in df.groupby("label"):
            n = min(len(group), per_class)
            parts.append(group.sample(n=n, random_state=42))
        df = pd.concat(parts, ignore_index=True)

    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    return df


# --------------------------------------------------------------------------------------
# MODEL BUILDING / TRAINING
# --------------------------------------------------------------------------------------
def build_model(vocab_size):
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM, input_length=MAX_SEQ_LEN),
        Bidirectional(LSTM(64, return_sequences=True)),
        Dropout(0.4),
        Bidirectional(LSTM(32)),
        Dropout(0.4),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(NUM_CLASSES, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def train_pipeline(df, epochs, batch_size, vocab_size, progress_callback=None):
    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(df["clean_text"])

    sequences = tokenizer.texts_to_sequences(df["clean_text"])
    X = pad_sequences(sequences, maxlen=MAX_SEQ_LEN, padding="post", truncating="post")
    y = to_categorical(df["label"], num_classes=NUM_CLASSES)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=df["label"]
    )

    model = build_model(min(vocab_size, len(tokenizer.word_index) + 1))

    class StreamlitProgress(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if progress_callback:
                progress_callback(epoch + 1, epochs, logs)

    callbacks = [EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
    if progress_callback:
        callbacks.append(StreamlitProgress())

    model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )

    return model, tokenizer


def save_artifacts(model, tokenizer, vocab_size):
    model.save(MODEL_PATH)
    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)
    with open(META_PATH, "wb") as f:
        pickle.dump({"vocab_size": vocab_size, "max_len": MAX_SEQ_LEN}, f)


def load_artifacts():
    model = load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


def artifacts_exist():
    return os.path.exists(MODEL_PATH) and os.path.exists(TOKENIZER_PATH) and os.path.exists(META_PATH)


def predict_emotion(model, tokenizer, text):
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_SEQ_LEN, padding="post", truncating="post")
    probs = model.predict(padded, verbose=0)[0]
    pred_label = int(np.argmax(probs))
    return pred_label, probs


@st.cache_resource(show_spinner=False)
def get_model_and_tokenizer():
    """
    Loads the model from disk if it was already trained before.
    Otherwise trains it once (using CSV_PATH / SAMPLE_SIZE / EPOCHS above),
    saves it to disk, and returns it. Cached so this only ever runs once
    per app process.
    """
    if artifacts_exist():
        return load_artifacts()

    if not os.path.exists(CSV_PATH):
        return None, None

    df = load_and_clean_data(CSV_PATH, sample_size=SAMPLE_SIZE)
    model, tokenizer = train_pipeline(df, EPOCHS, BATCH_SIZE, VOCAB_SIZE)
    save_artifacts(model, tokenizer, VOCAB_SIZE)
    return model, tokenizer


# --------------------------------------------------------------------------------------
# MAIN UI
# --------------------------------------------------------------------------------------
import streamlit.components.v1 as components

# Hide default Streamlit styles and inject our custom CSS
st.markdown("""
<style>
/* Custom Color Palette: #41436A, #984063, #F64668, #FE9677 */
:root {
    --bg-color: #2a3245;
    --glass-bg: rgba(255, 255, 255, 0.03);
    --glass-border: rgba(255, 255, 255, 0.1);
    --color-1: #41436A;
    --color-2: #984063;
    --color-3: #F64668;
    --color-4: #FE9677;
}

/* Base App Styling */
.stApp {
    background: radial-gradient(circle at 50% 50%, var(--color-1) 0%, var(--bg-color) 100%) !important;
    color: #f0f6fc;
}

/* Center Content & Glassmorphism Card */
.block-container {
    max-width: 600px !important;
    padding-top: 2rem !important;
    padding-bottom: 2rem !important;
    margin: 0 auto !important;
    display: flex;
    flex-direction: column;
    justify-content: center;
    min-height: 100vh;
}

[data-testid="stVerticalBlock"] {
    background: var(--glass-bg);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--glass-border);
    border-radius: 24px;
    padding: 2rem;
    box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
}

/* Headers */
h1 {
    font-size: 2.2rem !important;
    font-weight: 800 !important;
    text-align: center;
    background: linear-gradient(135deg, #fff, var(--color-4));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    padding-bottom: 10px;
}
.subtitle {
    text-align: center;
    color: #d0d7de;
    font-weight: 300;
    margin-bottom: 20px;
}

/* Button Styling */
.stButton > button {
    width: 100%;
    padding: 1rem !important;
    border: none !important;
    border-radius: 12px !important;
    background: linear-gradient(90deg, var(--color-2), var(--color-3)) !important;
    color: white !important;
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 15px rgba(246, 70, 104, 0.4) !important;
    transition: all 0.3s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(246, 70, 104, 0.6) !important;
}

/* Text Area */
.stTextArea textarea {
    background: rgba(0, 0, 0, 0.2) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 12px !important;
    color: white !important;
}
.stTextArea textarea:focus {
    border-color: var(--color-3) !important;
    box-shadow: 0 0 0 2px rgba(246, 70, 104, 0.2) !important;
}

/* Progress bar */
.stProgress > div > div > div > div {
    background-color: var(--color-3) !important;
}

/* Hide header and footer */
header {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>Emotion Detection using AI</h1>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Discover the emotion hidden in your words.</div>", unsafe_allow_html=True)

def get_avatar_html(emotion):
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
    body {{
        margin: 0; padding: 0; background: transparent;
        display: flex; justify-content: center; align-items: center;
        height: 180px; overflow: hidden;
    }}
    .avatar-container {{ position: relative; perspective: 800px; }}
    .avatar-head {{
        width: 140px; height: 120px;
        background: radial-gradient(circle at 30% 30%, #ffffff, #dce4ee 40%, #8b949e 100%);
        border-radius: 45%;
        box-shadow: inset -10px -10px 20px rgba(0,0,0,0.3), 0 15px 25px rgba(0,0,0,0.4);
        position: relative; display: flex; justify-content: center; align-items: center;
        transition: transform 0.6s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.6s ease;
        transform-style: preserve-3d;
    }}
    .avatar-face {{ width: 100%; height: 100%; position: relative; display: flex; justify-content: center; transition: all 0.5s ease; }}
    .eye {{
        width: 20px; height: 28px; background: #161b22; border-radius: 50%;
        position: absolute; top: 40px; transition: all 0.4s ease;
        box-shadow: inset -2px -2px 4px rgba(0,0,0,0.5); overflow: hidden;
    }}
    .eye::after {{ content: ''; position: absolute; top: 4px; left: 4px; width: 8px; height: 8px; background: white; border-radius: 50%; box-shadow: 0 0 4px rgba(255,255,255,0.8); }}
    .eye.left {{ left: 35px; }} .eye.right {{ right: 35px; }}
    .mouth {{ position: absolute; bottom: 25px; width: 24px; height: 4px; background: #161b22; border-radius: 10px; transition: all 0.4s ease; }}
    .blush {{ position: absolute; top: 60px; width: 20px; height: 10px; background: rgba(255, 100, 100, 0.6); border-radius: 50%; filter: blur(4px); opacity: 0; transition: opacity 0.4s ease; }}
    .blush.left {{ left: 15px; }} .blush.right {{ right: 15px; }}
    .eyebrow {{ position: absolute; top: 25px; width: 24px; height: 6px; background: #161b22; border-radius: 4px; opacity: 0; transition: all 0.4s ease; }}
    .eyebrow.left {{ left: 30px; transform: rotate(0deg); }} .eyebrow.right {{ right: 30px; transform: rotate(0deg); }}
    
    .avatar-head.Happy {{ transform: translateY(-5px) rotate(5deg); box-shadow: 0 15px 30px rgba(254, 150, 119, 0.4); }}
    .avatar-head.Happy .eye {{ height: 12px; top: 48px; border-radius: 10px 10px 0 0; }}
    .avatar-head.Happy .mouth {{ width: 30px; height: 15px; border-radius: 0 0 15px 15px; bottom: 20px;}}
    .avatar-head.Sad {{ transform: translateY(10px) rotate(-3deg); box-shadow: 0 10px 20px rgba(65, 67, 106, 0.3); }}
    .avatar-head.Sad .eye {{ height: 20px; top: 45px; opacity: 0.8; }}
    .avatar-head.Sad .mouth {{ width: 20px; height: 8px; border-radius: 10px 10px 0 0; bottom: 20px;}}
    .avatar-head.Sad .eyebrow {{ opacity: 1; top: 35px; }} .avatar-head.Sad .eyebrow.left {{ transform: rotate(-15deg); }} .avatar-head.Sad .eyebrow.right {{ transform: rotate(15deg); }}
    .avatar-head.Angry {{ transform: scale(1.05); box-shadow: 0 15px 30px rgba(246, 70, 104, 0.5); background: radial-gradient(circle at 30% 30%, #ffcccc, #dce4ee 50%, #8b949e 100%); }}
    .avatar-head.Angry .eye {{ height: 14px; top: 45px; border-radius: 10px; }}
    .avatar-head.Angry .mouth {{ width: 15px; height: 6px; border-radius: 2px; }}
    .avatar-head.Angry .eyebrow {{ opacity: 1; top: 35px; }} .avatar-head.Angry .eyebrow.left {{ transform: rotate(25deg); left: 32px;}} .avatar-head.Angry .eyebrow.right {{ transform: rotate(-25deg); right: 32px;}}
    .avatar-head.Fear {{ transform: translateY(-10px) scale(0.95); box-shadow: 0 5px 15px rgba(152, 64, 99, 0.4); }}
    .avatar-head.Fear .eye {{ width: 22px; height: 32px; top: 38px; }}
    .avatar-head.Fear .mouth {{ width: 14px; height: 18px; border-radius: 50%; }}
    .avatar-head.Surprise {{ transform: translateY(-5px); }}
    .avatar-head.Surprise .eye {{ width: 24px; height: 34px; top: 35px; }}
    .avatar-head.Surprise .mouth {{ width: 16px; height: 22px; border-radius: 50%; bottom: 15px; }}
    .avatar-head.Surprise .eyebrow {{ opacity: 1; top: 20px; }}
    .avatar-head.Love {{ transform: rotate(-3deg); box-shadow: 0 15px 30px rgba(246, 70, 104, 0.4); }}
    .avatar-head.Love .eye {{ height: 12px; top: 48px; border-radius: 10px 10px 0 0; }}
    .avatar-head.Love .mouth {{ width: 25px; height: 12px; border-radius: 0 0 15px 15px; }}
    .avatar-head.Love .blush {{ opacity: 1; }}
    .avatar-head.Neutral {{ animation: breathe 4s ease-in-out infinite; }}
    @keyframes breathe {{ 0%, 100% {{ transform: translateY(0) scale(1); }} 50% {{ transform: translateY(-4px) scale(1.02); }} }}
    @keyframes blink {{ 0%, 95%, 100% {{ transform: scaleY(1); }} 97% {{ transform: scaleY(0.1); }} }}
    .avatar-head .eye {{ animation: blink 5s infinite; }}
    
    /* Particles */
    .particle {{ position: absolute; animation: floatUp 3s ease-in forwards; font-size: 1.5rem; }}
    @keyframes floatUp {{ 0% {{ transform: translateY(0) scale(0.5); opacity: 0; }} 20% {{ opacity: 1; }} 100% {{ transform: translateY(-100px) scale(1.5); opacity: 0; }} }}
    </style>
    </head>
    <body>
    <div class="avatar-container">
        <div class="avatar-head {emotion}">
            <div class="avatar-face">
                <div class="eyebrow left"></div><div class="eyebrow right"></div>
                <div class="eye left"></div><div class="eye right"></div>
                <div class="blush left"></div><div class="blush right"></div>
                <div class="mouth"></div>
            </div>
        </div>
    </div>
    <script>
        const emotion = "{emotion}";
        if (emotion !== "Neutral") {{
            const emojis = {{Happy:'✨', Sad:'💧', Angry:'💢', Fear:'〰️', Surprise:'❕', Love:'❤️'}};
            const container = document.querySelector('.avatar-container');
            if (emojis[emotion]) {{
                for(let i=0; i<3; i++) {{
                    setTimeout(() => {{
                        let p = document.createElement('div');
                        p.className = 'particle'; p.innerText = emojis[emotion];
                        p.style.left = (Math.random() * 80 + 10) + '%';
                        p.style.bottom = '50%';
                        container.appendChild(p);
                        setTimeout(() => p.remove(), 3000);
                    }}, i * 400);
                }}
            }}
        }}
    </script>
    </body>
    </html>
    """

if 'current_emotion' not in st.session_state:
    st.session_state.current_emotion = "Neutral"
if 'prediction_data' not in st.session_state:
    st.session_state.prediction_data = None

# Render the Avatar component inside an iframe
components.html(get_avatar_html(st.session_state.current_emotion), height=190)

if not os.path.exists(CSV_PATH) and not artifacts_exist():
    st.error(
        f"Dataset not found at `{CSV_PATH}`. Update the `CSV_PATH` variable near the "
        "top of app.py to point at your emotions.csv file, then restart the app."
    )
    st.stop()

if not artifacts_exist():
    with st.spinner("First-time setup: training the model on your dataset. This happens only once..."):
        model, tokenizer = get_model_and_tokenizer()
else:
    model, tokenizer = get_model_and_tokenizer()

if model is None or tokenizer is None:
    st.error("Could not load or train the model. Check that CSV_PATH is correct.")
    st.stop()

user_text = st.text_area(
    "Enter a sentence:",
    placeholder="e.g. I can't believe I got the job, I'm so thrilled!",
    height=100,
    label_visibility="collapsed"
)
predict_btn = st.button("Analyze Emotion", type="primary", use_container_width=True)

if predict_btn and user_text.strip():
    label, probs = predict_emotion(model, tokenizer, user_text)
    
    st.session_state.current_emotion = LABEL_MAP[label]
    st.session_state.prediction_data = {
        'label': label,
        'probs': probs,
        'emotion_name': LABEL_MAP[label],
        'emoji': EMOJI_MAP[label]
    }
    st.rerun()

elif predict_btn:
    st.error("Please type a sentence first.")

if st.session_state.prediction_data:
    data = st.session_state.prediction_data
    st.markdown(f"<h2 style='text-align: center; color: var(--color-4);'>{data['emoji']} Predicted Emotion: <strong>{data['emotion_name']}</strong></h2>", unsafe_allow_html=True)
    st.progress(float(data['probs'][data['label']]), text=f"Confidence: {data['probs'][data['label']]:.2%}")
