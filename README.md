# Audify

[![CI](https://github.com/harshakhiltaylor/Audify/actions/workflows/ci.yml/badge.svg)](https://github.com/harshakhiltaylor/Audify/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Audify removes background noise from speech in the browser. Upload a clip or record
from your microphone, then switch between two neural networks while it plays: a residual
DNN and a BiLSTM with temporal attention, both trained on VoiceBank-DEMAND.

**Live demo: [audify-ecru.vercel.app](https://audify-ecru.vercel.app)** (the first request
after idle time takes about 5 seconds)

![Audify screenshot](docs/screenshot.png)

## Features

- Upload audio (WAV, MP3, FLAC, M4A, WebM) or record live
- Run either model, or both side by side
- Synced playback: switch versions without losing your place
- Spectrograms drawn in the browser
- Built-in sample clips
- PESQ, STOI and segmental SNR when you supply a clean reference
- FastAPI backend with interactive docs at `/docs`

## Results

Averages over 30 clips sampled from the VoiceBank-DEMAND test set. Higher is better.

| Model              | PESQ (WB) | STOI  | Segmental SNR |
|--------------------|-----------|-------|---------------|
| Noisy input        | 2.08      | 0.912 | 2.25 dB       |
| DNN                | 2.23      | 0.917 | 3.36 dB       |
| BiLSTM + Attention | **2.40**  | 0.915 | **3.98 dB**   |

The BiLSTM is the better model. Both work best on steady background noise. Sudden sounds such
as clicks and taps are only partly removed.

## Quick start

### Docker

```bash
docker build -t audify .
docker run --rm -p 8000:80 audify
```

Open http://localhost:8000.

### Local development

You need Python 3.11, Node.js 24 and [ffmpeg](https://ffmpeg.org).

```bash
# Terminal 1: API on http://localhost:8000
cd backend
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload

# Terminal 2: UI on http://localhost:3000
cd frontend
npm ci
npm run dev
```

Run the tests with `pytest` from `backend/` and `npm test` from `frontend/`.

## Project structure

```
├── backend/
│   ├── app/
│   │   ├── main.py          FastAPI entry point, also serves the built UI
│   │   ├── api/             Endpoints
│   │   ├── models/          Architectures, inference and model loading
│   │   └── utils/           Audio I/O, STFT, metrics, spectrograms
│   ├── saved_models/        ONNX models and normalization statistics
│   └── tests/
├── frontend/
│   └── src/
│       ├── components/      Page sections
│       ├── components/ui/   Shared UI in shadcn layout
│       ├── hooks/           Synced playback and recording
│       └── lib/             API client, WAV and spectrogram code
├── training/
│   ├── train.py             Google Colab training script
│   ├── export_onnx.py       Converts the Keras checkpoints for the backend
│   └── checkpoints/         Trained Keras models
├── Dockerfile               UI and API in one image
└── vercel.json              Deployment: UI on the CDN, API in the container
```

## API

| Method | Endpoint              | Description                   |
|--------|-----------------------|-------------------------------|
| GET    | `/api/v1/health`      | Model loading status          |
| POST   | `/api/v1/enhance`     | Enhance an uploaded file      |
| POST   | `/api/v1/enhance-mic` | Enhance base64-encoded audio  |

```bash
curl -F "noisy_file=@noisy.wav" -F "clean_file=@clean.wav" \
  "http://localhost:8000/api/v1/enhance?model_type=both"
```

`model_type` is `dnn`, `lstm` or `both`. `clean_file` is optional and enables the metrics.
Add `plots=false` to leave out the spectrogram images.

## How it works

1. Resample to 16 kHz mono, match the volume of the training data, and compute the STFT
   (512-point window, 256 hop).
2. Predict the clean log-magnitude spectrum of each frame, never louder than the input.
3. Combine it with the noisy phase and invert the STFT.

| Model              | Input per frame       | Layers                                                                       |
|--------------------|-----------------------|------------------------------------------------------------------------------|
| DNN                | 3 frames × 257 bins   | Dense 1024, residual block 1024, Dense 512, residual block 512, Dense 257    |
| BiLSTM + Attention | 11 frames × 257 bins  | BiLSTM 512, temporal attention, Dense 256, Dense 257                         |

## Training

Paste the cells of `training/train.py` into a Google Colab GPU notebook and add your
Kaggle credentials in cell 2. Then:

1. Copy the two `.keras` files into `training/checkpoints/` and the two `.npz` files into
   `backend/saved_models/`.
2. Convert the models: `pip install onnx h5py numpy && python training/export_onnx.py`

Always replace the `.npz` files together with the models. The bundled BiLSTM was trained
on features that were not normalized, so its `lstm_norm_params.npz` holds mean 0 and std 1.

## Configuration

| Variable            | Default                               | Purpose                    |
|---------------------|---------------------------------------|----------------------------|
| `MAX_DURATION_SEC`  | `120`                                 | Longest accepted clip      |
| `DNN_MODEL_PATH`    | `saved_models/dnn_best.onnx`          | DNN model                  |
| `LSTM_MODEL_PATH`   | `saved_models/lstm_best.onnx`         | BiLSTM model               |
| `NORM_FILE`         | `saved_models/norm_params.npz`        | DNN normalization          |
| `LSTM_NORM_FILE`    | `saved_models/lstm_norm_params.npz`   | BiLSTM normalization       |
| `FRONTEND_DIR`      | `frontend/build`                      | Built UI to serve          |
| `VITE_API_URL`      | `/api/v1`                             | API base URL at build time |

## Version 1

The original Flask app is preserved at the
[`v1.0` tag](https://github.com/harshakhiltaylor/Audify/tree/v1.0).

## License

[MIT](LICENSE). The test and sample clips come from VoiceBank-DEMAND (CC BY 4.0).
The background is adapted from [Paper Shaders](https://shaders.paper.design/grain-gradient) (Apache-2.0).

## Contact

Harsh Tailor: [github.com/harshakhiltaylor](https://github.com/harshakhiltaylor)
