# =============================================================================
# colab/train.py — Complete training pipeline for Google Colab
# Trains both DNN and LSTM+Attention models on VoiceBank-DEMAND
# =============================================================================
# USAGE IN COLAB:
#   1. Upload this file or paste cell-by-cell
#   2. Run CELL 1 first (installs), restart runtime, then run from CELL 2
# =============================================================================


# -----------------------------------------------------------------------------
# CELL 1 — Install dependencies  (restart runtime after this)
# -----------------------------------------------------------------------------
"""
!pip install pesq pystoi librosa soundfile tqdm scipy tensorflow
"""


# -----------------------------------------------------------------------------
# CELL 2 — Kaggle dataset download
# -----------------------------------------------------------------------------
"""
import os, json

# Paste your Kaggle credentials here
kaggle_creds = {"username": "YOUR_USERNAME", "key": "YOUR_API_KEY"}

os.makedirs("/root/.config/kaggle", exist_ok=True)
with open("/root/.config/kaggle/kaggle.json", "w") as f:
    json.dump(kaggle_creds, f)
os.chmod("/root/.config/kaggle/kaggle.json", 0o600)

!pip install -q kaggle
!kaggle datasets download -d jiangwq666/voicebank-demand \
    -p /content/voicebank_demand --unzip

print("Dataset ready.")
"""


# -----------------------------------------------------------------------------
# CELL 3 — Global configuration
# -----------------------------------------------------------------------------

import os, math, random, glob
import numpy as np
import scipy.signal.windows
import librosa
import soundfile as sf
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    Dense, Input, BatchNormalization, Dropout,
    Add, Activation, LSTM, Bidirectional,
    Flatten, Reshape, Multiply, Lambda
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)
from tqdm import tqdm
import matplotlib.pyplot as plt

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

# ── STFT config ───────────────────────────────────────────────────────────────
SR         = 16000
WIN_LEN    = 512
HOP_LEN    = 256
N_FFT      = 512
N_BINS     = 257
CONTEXT    = 1
INPUT_DIM  = (2 * CONTEXT + 1) * N_BINS   # 771
T_SEQ      = 11

# ── Training config ───────────────────────────────────────────────────────────
EPOCHS     = 100
BATCH_DNN  = 256
BATCH_LSTM = 128
LR         = 1e-3
VAL_SPLIT  = 0.1

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR    = "/content/voicebank_demand"
TRAIN_NOISY = os.path.join(DATA_DIR, "noisy_trainset_28spk_wav")
TRAIN_CLEAN = os.path.join(DATA_DIR, "clean_trainset_28spk_wav")
TEST_NOISY  = os.path.join(DATA_DIR, "noisy_testset_wav")
TEST_CLEAN  = os.path.join(DATA_DIR, "clean_testset_wav")
OUT_DIR     = "/content/saved_models"
os.makedirs(OUT_DIR, exist_ok=True)

print(f"✅ Config ready.  Input dim = {INPUT_DIM}")


# -----------------------------------------------------------------------------
# CELL 4 — Audio utilities
# -----------------------------------------------------------------------------

def load_wav(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y.astype(np.float32)

def stft(y):
    win   = scipy.signal.windows.hann(WIN_LEN, sym=False).astype(np.float32)
    D     = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LEN,
                         win_length=WIN_LEN, window=win, center=True)
    mag   = np.abs(D).astype(np.float32)
    phase = D / (mag + 1e-8)
    return mag, phase

def log_mag(mag):
    return np.log1p(mag).astype(np.float32)

def ctx_stack(lm):
    padded = np.pad(lm, ((0,0),(CONTEXT,CONTEXT)), mode="edge")
    T = lm.shape[1]
    return np.array([padded[:,t:t+2*CONTEXT+1].flatten(order="F")
                     for t in range(T)], dtype=np.float32)

def lstm_seqs(lm):
    pad = T_SEQ//2
    p   = np.pad(lm, ((0,0),(pad,pad)), mode="edge")
    T   = lm.shape[1]
    return np.array([p[:,t:t+T_SEQ].T for t in range(T)], dtype=np.float32)

def istft(mag, phase, length=None):
    win = scipy.signal.windows.hann(WIN_LEN, sym=False).astype(np.float32)
    return librosa.istft(mag*phase, hop_length=HOP_LEN, win_length=WIN_LEN,
                         window=win, center=True, length=length).astype(np.float32)

def build_pairs(noisy_dir, clean_dir):
    files = sorted(glob.glob(os.path.join(noisy_dir, "*.wav")))
    return [(f, os.path.join(clean_dir, os.path.basename(f)))
            for f in files if os.path.exists(
                os.path.join(clean_dir, os.path.basename(f)))]

train_pairs = build_pairs(TRAIN_NOISY, TRAIN_CLEAN)
test_pairs  = build_pairs(TEST_NOISY,  TEST_CLEAN)
print(f"  Train pairs : {len(train_pairs)}")
print(f"  Test  pairs : {len(test_pairs)}")


# -----------------------------------------------------------------------------
# CELL 5 — Normalization statistics (Welford online algorithm)
# -----------------------------------------------------------------------------

def compute_norm_stats(pairs, mode="dnn"):
    """mode = 'dnn' (flat 771) or 'lstm' (seq 11x257)"""
    shape = (INPUT_DIM,) if mode == "dnn" else (T_SEQ, N_BINS)
    n, mean, M2 = 0, np.zeros(shape), np.zeros(shape)
    for np_path, _ in tqdm(pairs, desc=f"Stats [{mode}]"):
        y_n  = load_wav(np_path)
        mag, _ = stft(y_n)
        lm   = log_mag(mag)
        X    = ctx_stack(lm) if mode == "dnn" else lstm_seqs(lm)
        for x in X:
            n += 1; delta = x - mean
            mean += delta / n; M2 += delta * (x - mean)
    std = np.sqrt(M2 / (n-1)).astype(np.float32)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std

DNN_NORM  = os.path.join(OUT_DIR, "norm_params.npz")
LSTM_NORM = os.path.join(OUT_DIR, "lstm_norm_params.npz")

if os.path.exists(DNN_NORM):
    d = np.load(DNN_NORM); mean_dnn, std_dnn = d["mean"], d["std"]
    print("⏩ DNN norm loaded.")
else:
    mean_dnn, std_dnn = compute_norm_stats(train_pairs, "dnn")
    np.savez(DNN_NORM, mean=mean_dnn, std=std_dnn)
    print("✅ DNN norm saved.")

if os.path.exists(LSTM_NORM):
    d = np.load(LSTM_NORM); mean_lstm, std_lstm = d["mean"], d["std"]
    print("⏩ LSTM norm loaded.")
else:
    mean_lstm, std_lstm = compute_norm_stats(train_pairs, "lstm")
    np.savez(LSTM_NORM, mean=mean_lstm, std=std_lstm)
    print("✅ LSTM norm saved.")


# -----------------------------------------------------------------------------
# CELL 6 — Data generators
# -----------------------------------------------------------------------------

class DNNGenerator(tf.keras.utils.Sequence):
    def __init__(self, pairs, mean, std, batch=BATCH_DNN, shuffle=True):
        self.mean=mean; self.std=std; self.batch=batch; self.shuffle=shuffle
        self._cache = []
        print("  🔄 Caching DNN features ...")
        for np_path, cl_path in tqdm(pairs):
            yn = load_wav(np_path); yc = load_wav(cl_path)
            mn = min(len(yn),len(yc)); yn,yc = yn[:mn],yc[:mn]
            nm,_ = stft(yn); cm,_ = stft(yc)
            X = ctx_stack(log_mag(nm)); Y = log_mag(cm).T
            X = (X - mean) / std
            for x,y in zip(X,Y): self._cache.append((x,y))
        self._idx = np.arange(len(self._cache))
        print(f"  ✅ {len(self._cache):,} frames cached.")

    def __len__(self): return math.ceil(len(self._cache)/self.batch)
    def __getitem__(self, i):
        bi = self._idx[i*self.batch:(i+1)*self.batch]
        return (np.array([self._cache[j][0] for j in bi], np.float32),
                np.array([self._cache[j][1] for j in bi], np.float32))
    def on_epoch_end(self):
        if self.shuffle: np.random.shuffle(self._idx)


class LSTMGenerator(tf.keras.utils.Sequence):
    def __init__(self, pairs, mean, std, batch=BATCH_LSTM, shuffle=True):
        self.mean=mean; self.std=std; self.batch=batch; self.shuffle=shuffle
        self._cache = []
        print("  🔄 Caching LSTM features ...")
        for np_path, cl_path in tqdm(pairs):
            yn = load_wav(np_path); yc = load_wav(cl_path)
            mn = min(len(yn),len(yc)); yn,yc = yn[:mn],yc[:mn]
            nm,_ = stft(yn); cm,_ = stft(yc)
            X = lstm_seqs(log_mag(nm)); Y = log_mag(cm).T
            X = (X - mean) / std
            for x,y in zip(X,Y): self._cache.append((x,y))
        self._idx = np.arange(len(self._cache))
        print(f"  ✅ {len(self._cache):,} sequences cached.")

    def __len__(self): return math.ceil(len(self._cache)/self.batch)
    def __getitem__(self, i):
        bi = self._idx[i*self.batch:(i+1)*self.batch]
        return (np.array([self._cache[j][0] for j in bi], np.float32),
                np.array([self._cache[j][1] for j in bi], np.float32))
    def on_epoch_end(self):
        if self.shuffle: np.random.shuffle(self._idx)


# Split
random.shuffle(train_pairs)
split = int(len(train_pairs)*(1-VAL_SPLIT))
tr, vl = train_pairs[:split], train_pairs[split:]
print(f"\nTrain: {len(tr)}  Val: {len(vl)}")


# -----------------------------------------------------------------------------
# CELL 7 — Build DNN model (771→1024→512→257)
# -----------------------------------------------------------------------------

def res_block(x, units, dr, name):
    sc = x
    o = Dense(units, use_bias=False, name=f"{name}_d1")(x)
    o = BatchNormalization(name=f"{name}_bn1")(o)
    o = Activation("relu", name=f"{name}_r1")(o)
    o = Dropout(dr, name=f"{name}_dp1")(o)
    o = Dense(units, use_bias=False, name=f"{name}_d2")(o)
    o = BatchNormalization(name=f"{name}_bn2")(o)
    if sc.shape[-1] != units:
        sc = Dense(units, use_bias=False, name=f"{name}_pr")(sc)
        sc = BatchNormalization(name=f"{name}_pb")(sc)
    o = Add(name=f"{name}_add")([o,sc])
    o = Activation("relu", name=f"{name}_r2")(o)
    return o

def build_dnn(dr=0.2):
    inp = Input(shape=(INPUT_DIM,))
    x = Dense(1024, use_bias=False)(inp)
    x = BatchNormalization()(x); x = Activation("relu")(x); x = Dropout(dr)(x)
    x = res_block(x, 1024, dr, "r1")
    x = Dense(512, use_bias=False)(x)
    x = BatchNormalization()(x); x = Activation("relu")(x); x = Dropout(dr)(x)
    x = res_block(x, 512, dr, "r2")
    out = Dense(N_BINS, activation="linear")(x)
    m = Model(inp, out, name="EnhancedDNN")
    m.compile(Adam(LR), "mse", metrics=["mae"])
    return m

dnn = build_dnn()
dnn.summary()


# -----------------------------------------------------------------------------
# CELL 8 — Build LSTM+Attention model
# -----------------------------------------------------------------------------

def attn_layer(x, name="attn"):
    s = Dense(1, activation="tanh", name=f"{name}_s")(x)
    s = Flatten(name=f"{name}_f")(s)
    w = Activation("softmax", name=f"{name}_w")(s)
    we = Reshape((T_SEQ,1), name=f"{name}_r")(w)
    c = Multiply(name=f"{name}_m")([x, we])
    c = Lambda(lambda v: tf.reduce_sum(v, axis=1), name=f"{name}_c")(c)
    return c, w

def build_lstm():
    inp = Input(shape=(T_SEQ, N_BINS))
    x = Bidirectional(LSTM(512, return_sequences=True,
                            dropout=0.2, recurrent_dropout=0.1))(inp)
    ctx, _ = attn_layer(x)
    x = Dense(256, use_bias=False)(ctx)
    x = BatchNormalization()(x); x = Activation("relu")(x); x = Dropout(0.2)(x)
    out = Dense(N_BINS, activation="linear")(x)
    m = Model(inp, out, name="LSTM_Attention")
    m.compile(Adam(LR), "mse", metrics=["mae"])
    return m

lstm_model = build_lstm()
lstm_model.summary()


# -----------------------------------------------------------------------------
# CELL 9 — Train DNN
# -----------------------------------------------------------------------------

DNN_PATH = os.path.join(OUT_DIR, "dnn_best.keras")
callbacks = [
    ModelCheckpoint(DNN_PATH, monitor="val_loss",
                    save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_loss", patience=15,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                      patience=7, min_lr=1e-6, verbose=1),
]

print("\n📦 Building DNN generators ...")
dnn_tr  = DNNGenerator(tr, mean_dnn, std_dnn, shuffle=True)
dnn_val = DNNGenerator(vl, mean_dnn, std_dnn, shuffle=False)

print("\n🚀 Training DNN ...")
dnn_history = dnn.fit(dnn_tr, validation_data=dnn_val,
                       epochs=EPOCHS, callbacks=callbacks, verbose=1)
print("✅ DNN training complete.")


# -----------------------------------------------------------------------------
# CELL 10 — Train LSTM
# -----------------------------------------------------------------------------

LSTM_PATH = os.path.join(OUT_DIR, "lstm_best.keras")
lstm_callbacks = [
    ModelCheckpoint(LSTM_PATH, monitor="val_loss",
                    save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_loss", patience=15,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                      patience=7, min_lr=1e-6, verbose=1),
]

print("\n📦 Building LSTM generators ...")
lstm_tr  = LSTMGenerator(tr, mean_lstm, std_lstm, shuffle=True)
lstm_val = LSTMGenerator(vl, mean_lstm, std_lstm, shuffle=False)

print("\n🚀 Training LSTM+Attention ...")
lstm_history = lstm_model.fit(lstm_tr, validation_data=lstm_val,
                               epochs=EPOCHS, callbacks=lstm_callbacks,
                               verbose=1)
print("✅ LSTM training complete.")


# -----------------------------------------------------------------------------
# CELL 11 — Training curves
# -----------------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, h, label, color in [
    (axes[0], dnn_history,  "DNN",           "#00D4FF"),
    (axes[1], lstm_history, "LSTM+Attention", "#7B61FF"),
]:
    ax.plot(h.history["loss"],     label="Train", linewidth=2, color=color)
    ax.plot(h.history["val_loss"], label="Val",   linewidth=2,
            color=color, linestyle="--")
    ax.set_title(f"{label} — MSE Loss", fontsize=13)
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE")
    ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "training_curves.png"), dpi=150)
plt.show()


# -----------------------------------------------------------------------------
# CELL 12 — Evaluation
# -----------------------------------------------------------------------------

from pesq import pesq as pesq_fn
from pystoi import stoi as stoi_fn

def seg_snr(c, e, fl=256, hop=128):
    n=min(len(c),len(e)); c,e=c[:n],e[:n]
    vals=[]
    for s in range(0,n-fl,hop):
        cv,ev=c[s:s+fl],e[s:s+fl]
        sp,np_=np.dot(cv,cv),np.dot(cv-ev,cv-ev)
        if sp>1e-8 and np_>1e-10: vals.append(10*np.log10(sp/np_))
    return float(np.mean(np.clip(vals,-10,35))) if vals else 0.0

def infer_dnn(y, model, mean, std):
    mg,ph=stft(y)
    X=(ctx_stack(log_mag(mg))-mean)/std
    Yp=model.predict(X,batch_size=512,verbose=0)
    return istft(np.expm1(np.clip(Yp.T,0,None)).astype(np.float32),ph,len(y))

def infer_lstm(y, model, mean, std):
    mg,ph=stft(y)
    X=(lstm_seqs(log_mag(mg))-mean)/std
    Yp=model.predict(X,batch_size=256,verbose=0)
    return istft(np.expm1(np.clip(Yp.T,0,None)).astype(np.float32),ph,len(y))

from tensorflow.keras.models import load_model
best_dnn  = load_model(DNN_PATH)
best_lstm = load_model(LSTM_PATH, safe_mode=False)  # contains a Lambda layer

results = {"noisy":[], "dnn":[], "lstm":[]}

print("\n📊 Evaluating on test set ...")
for np_path, cl_path in tqdm(test_pairs[:100], desc="Eval"):  # first 100 for speed
    yn = load_wav(np_path); yc = load_wav(cl_path)
    yd = infer_dnn(yn,  best_dnn,  mean_dnn,  std_dnn)
    yl = infer_lstm(yn, best_lstm, mean_lstm, std_lstm)
    n  = min(len(yc),len(yn),len(yd),len(yl))
    yc,yn,yd,yl = yc[:n],yn[:n],yd[:n],yl[:n]

    for key, ye in [("noisy",yn),("dnn",yd),("lstm",yl)]:
        try: pv=pesq_fn(SR,yc,ye,"wb")
        except: pv=0.0
        try: sv=stoi_fn(yc,ye,SR,extended=False)
        except: sv=0.0
        results[key].append({"pesq":pv,"stoi":sv,"snr":seg_snr(yc,ye)})

print("\n"+"="*60)
print("   EVALUATION RESULTS")
print("="*60)
print(f"  {'Model':<12} {'PESQ':>8} {'STOI':>8} {'Seg-SNR':>10}")
print("-"*60)
for key in ["noisy","dnn","lstm"]:
    r = results[key]
    print(f"  {key:<12}"
          f" {np.nanmean([x['pesq'] for x in r]):>8.3f}"
          f" {np.nanmean([x['stoi'] for x in r]):>8.3f}"
          f" {np.nanmean([x['snr']  for x in r]):>10.3f}")
print("="*60)


# -----------------------------------------------------------------------------
# CELL 13 — Download models to Google Drive
# -----------------------------------------------------------------------------
"""
from google.colab import drive
import shutil

drive.mount("/content/drive")
DRIVE_DIR = "/content/drive/MyDrive/SpeechEnhancement/saved_models"
os.makedirs(DRIVE_DIR, exist_ok=True)
shutil.copytree(OUT_DIR, DRIVE_DIR, dirs_exist_ok=True)
print(f"✅ Models saved to Drive → {DRIVE_DIR}")
"""

print("\n🎉 Training complete! Saved models in:", OUT_DIR)
print("   Files:", os.listdir(OUT_DIR))
