# Speech Enhancement — DNN + LSTM+Attention
## VoiceBank-DEMAND Dataset | FastAPI Backend | React Frontend

---

## Project Structure

```
speech_enhancement/
├── colab/
│   └── train.py              ← Complete Colab training script
├── backend/
│   ├── main.py               ← FastAPI app entry point
│   ├── requirements.txt
│   ├── saved_models/         ← Put your trained models here
│   │   ├── dnn_best.keras
│   │   ├── lstm_best.keras
│   │   ├── norm_params.npz
│   │   └── lstm_norm_params.npz
│   ├── api/
│   │   └── routes.py         ← All API endpoints
│   ├── models/
│   │   ├── dnn_model.py      ← DNN architecture + inference
│   │   ├── lstm_model.py     ← LSTM+Attention architecture + inference
│   │   └── loader.py         ← Model registry singleton
│   └── utils/
│       ├── audio.py          ← STFT, feature extraction, audio I/O
│       ├── metrics.py        ← PESQ, STOI, Seg-SNR
│       └── visualize.py      ← Spectrogram generation
└── frontend/
    ├── package.json
    ├── public/index.html
    └── src/
        ├── App.jsx           ← Main app component
        ├── index.js
        ├── components/
        │   ├── AudioPlayer.jsx
        │   ├── FileUploadPanel.jsx
        │   ├── MetricCard.jsx
        │   ├── MicrophonePanel.jsx
        │   ├── ModelResultPanel.jsx
        │   ├── SpectrogramView.jsx
        │   └── WaveformAnimation.jsx
        ├── hooks/
        │   ├── useEnhancement.js ← API calls
        │   └── useMicrophone.js  ← MediaRecorder logic
        └── utils/
            └── theme.js          ← Colour tokens
```

---

## STEP 1 — Train Models on Google Colab

1. Open [colab.research.google.com](https://colab.research.google.com)
2. Set runtime → **GPU (T4)**
3. Open `colab/train.py` and paste each cell in order
4. In **CELL 2**, fill in your Kaggle username and API key
5. Run all cells top to bottom
6. When complete, run the Drive download cell (CELL 13)
7. You will get these files in Google Drive:
   - `dnn_best.keras`
   - `lstm_best.keras`
   - `norm_params.npz`
   - `lstm_norm_params.npz`

---

## STEP 2 — Set Up Backend

```bash
# 1. Navigate to backend folder
cd speech_enhancement/backend

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create saved_models folder and copy your trained models
mkdir saved_models
# Copy dnn_best.keras, lstm_best.keras, norm_params.npz,
# lstm_norm_params.npz into saved_models/

# 5. Start the backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

**Verify backend:**
Open http://localhost:8000/api/v1/health — you should see:
```json
{"status":"ok","dnn_loaded":true,"lstm_loaded":true}
```

**API docs:** http://localhost:8000/docs

---

## STEP 3 — Set Up Frontend

```bash
# 1. Navigate to frontend folder
cd speech_enhancement/frontend

# 2. Install Node dependencies
npm install

# 3. Start the React app
npm start
```

Browser opens at **http://localhost:3000**

---

## API Endpoints

| Method | Endpoint            | Description                          |
|--------|---------------------|--------------------------------------|
| GET    | /api/v1/health      | Model loading status                 |
| POST   | /api/v1/enhance     | Enhance uploaded .wav file           |
| POST   | /api/v1/enhance-mic | Enhance base64 microphone audio      |

### /enhance Parameters
- `noisy_file` — required, .wav file
- `clean_file` — optional, enables PESQ/STOI/SNR metrics
- `model_type` — `dnn` | `lstm` | `both` (default: both)

---

## Using the App

### Upload Mode
1. Select a noisy `.wav` file
2. Optionally select the matching clean `.wav` (enables metrics)
3. Choose model: **DNN** / **LSTM+Attention** / **Compare Both**
4. Click **Enhance Speech**
5. Listen to enhanced audio, view spectrograms, compare metrics

### Microphone Mode
1. Click **Live Microphone** tab
2. Click **Start** and allow microphone access
3. Speak or play audio near your mic
4. Click **Stop & Enhance**
5. Enhanced audio plays back immediately

---

## Model Architectures

### DNN (771 → 1024 → 512 → 257)
- Input: 3 context frames × 257 frequency bins = 771
- Entry: Dense(1024) + BatchNorm + ReLU + Dropout(0.2)
- ResBlock 1: Dense(1024) × 2 + BatchNorm + Skip connection
- Transition: Dense(512) + BatchNorm + ReLU + Dropout(0.2)
- ResBlock 2: Dense(512) × 2 + BatchNorm + Skip connection
- Output: Dense(257, linear)

### LSTM + Attention
- Input: Sequence of 11 frames × 257 bins
- BiLSTM(512): processes sequence forward + backward
- Temporal Attention: soft weights over 11 time steps
- Dense(256) + BatchNorm + ReLU + Dropout
- Output: Dense(257, linear)

---

## Environment Variables (Optional)

Override model paths:
```bash
export DNN_MODEL_PATH="path/to/dnn_best.keras"
export LSTM_MODEL_PATH="path/to/lstm_best.keras"
export NORM_FILE="path/to/norm_params.npz"
export LSTM_NORM_FILE="path/to/lstm_norm_params.npz"
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Health shows `false` | Check `saved_models/` has all 4 files |
| CORS error | Backend must be running on port 8000 |
| `pesq` import error | `pip install pesq pystoi` inside venv |
| Mic not working | Use http://localhost:3000 (not IP address) |
| `ModuleNotFoundError` in Colab | Restart runtime after CELL 1 |
| Dataset download fails | Use correct Kaggle credentials in CELL 2 |
