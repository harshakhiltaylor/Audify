# Audify

[![CI](https://github.com/harshakhiltaylor/Audify/actions/workflows/ci.yml/badge.svg)](https://github.com/harshakhiltaylor/Audify/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Audify removes background noise from speech in the browser. Upload a clip or record
from your microphone, then switch between three neural networks while it plays:
a residual DNN, a BiLSTM with temporal attention, and BiLSTM v2, which predicts a complex mask.
All three were trained for this project.

**Live demo: [audify-ecru.vercel.app](https://audify-ecru.vercel.app)** (the first request
after idle time takes about 5 seconds)

![Audify playing a cleaned recording, with its spectrogram and quality scores](docs/result.jpg)

<details>
<summary>Start page</summary>

![Audify start page with upload, recording and sample clips](docs/home.jpg)

</details>

## Features

- Upload audio (WAV, MP3, FLAC, M4A, WebM) or record live
- Run one model, or all three side by side
- Synced playback: switch versions without losing your place
- Quiet recordings are matched to the volume the models were trained on
- BiLSTM v2 keeps the original 20 dB below its result, so quiet words are not lost
- Spectrograms drawn in the browser
- Built-in sample clips
- PESQ, STOI and segmental SNR when you supply a clean reference
- FastAPI backend with interactive docs at `/docs`

## Results

Averages over 200 clips sampled from the VoiceBank-DEMAND test set. Higher is better.

| Model              | PESQ (WB) | STOI  | Segmental SNR |
|--------------------|-----------|-------|---------------|
| Noisy input        | 1.95      | 0.917 | 1.19 dB       |
| DNN                | 2.17      | 0.921 | 3.25 dB       |
| BiLSTM + Attention | 2.39      | 0.920 | 3.97 dB       |
| BiLSTM v2          | **2.79**  | **0.941** | **8.81 dB** |

BiLSTM v2 is the best model. It also handles low rumble, taps and dull microphones better than
the other two. A soft voice under loud taps can still come out faint.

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
│   │   ├── models/          Volume matching, inference and model loading
│   │   ├── utils/           Audio I/O, STFT, metrics, spectrograms
│   │   └── warmup.py        Fills the compile cache during the image build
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
│   ├── checkpoints/         Trained Keras models
│   └── v2/                  BiLSTM v2 in PyTorch: data, training, export
├── docs/                    Screenshots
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
  "http://localhost:8000/api/v1/enhance?model_type=all"
```

`model_type` is `v2`, `dnn`, `lstm`, `both` (`dnn` and `lstm`, the default) or `all`. `clean_file` is optional and enables the metrics.
Add `plots=false` to leave out the spectrogram images.

## How it works

1. Resample to 16 kHz mono, match the volume of the training data, and compute the STFT
   (512-point window, 256 hop).
2. Predict the clean log-magnitude spectrum of each frame, never louder than the input.
3. Combine it with the noisy phase and invert the STFT.

BiLSTM v2 works differently. It removes rumble below 80 Hz, reads up to 14 seconds at once, and
multiplies the STFT by a predicted mask. The mask is complex, but in tests it changed the phase by
only about 0.5°, so nearly all of the improvement comes from magnitude.

| Model              | Input per frame       | Layers                                                                       |
|--------------------|-----------------------|------------------------------------------------------------------------------|
| DNN                | 3 frames × 257 bins   | Dense 1024, residual block 1024, Dense 512, residual block 512, Dense 257    |
| BiLSTM + Attention | 11 frames × 257 bins  | BiLSTM 512, temporal attention, Dense 256, Dense 257                         |
| BiLSTM v2          | Whole STFT, 257 bins  | 3 convolutions, 2 blocks of BiLSTM over frequency and time, 3 deconvolutions |

## Training

### Current models

Paste the cells of `training/train.py` into a Google Colab GPU notebook and add your
Kaggle credentials in cell 2. Then:

1. Copy the two `.keras` files into `training/checkpoints/` and the two `.npz` files into
   `backend/saved_models/`.
2. Convert the models: `pip install onnx h5py numpy && python training/export_onnx.py`

Always replace the `.npz` files together with the models. The bundled BiLSTM was trained
on features that were not normalized, so its `lstm_norm_params.npz` holds mean 0 and std 1.

### BiLSTM v2

The training data mixes VoiceBank-DEMAND with everyday noises, simulated room echo, taps, rumble,
muffled voices, whispers and level changes.

```bash
pip install torch numpy pyarrow soundfile pyroomacoustics

# VoiceBank-DEMAND at 16 kHz (2.3 GB)
mkdir -p dataset/vb
for f in test-00000-of-00001 train-0000{0..4}-of-00005; do
  curl -fL -o dataset/vb/$f.parquet \
    https://huggingface.co/datasets/JacobLinCool/VoiceBank-DEMAND-16k/resolve/main/data/$f.parquet
done

# Noise recordings from MS-SNSD
git clone --depth 1 https://github.com/microsoft/MS-SNSD dataset/snsd

python training/v2/data.py     # decode the audio and simulate rooms
python training/v2/train.py    # about 3 hours on an Apple M5

# Fine-tune, then convert for the backend
python training/v2/train.py --name bilstm-v2.1 --init bilstm-v2 --steps 7000 --lr 5e-4
pip install onnx && python training/v2/export_onnx.py
```

Training saves its state every 500 steps to `dataset/runs/`. Run the same command again to resume.
The published model's first run used an earlier noise mix that still contained some voices, so a
new run will give slightly different scores.

## Deployment

The live site runs on [Vercel Services](https://vercel.com/docs/services), configured in
`vercel.json`. The CDN serves the UI, and the API runs as a container built from the
`Dockerfile`. Every push to `main` deploys to production, and pull requests get a preview.

Vercel limits request bodies to 4.5 MB. The container stops after 5 idle minutes, so the next
request takes a few seconds longer.

## Configuration

| Variable            | Default                               | Purpose                    |
|---------------------|---------------------------------------|----------------------------|
| `MAX_DURATION_SEC`  | `120`                                 | Longest accepted clip      |
| `DNN_MODEL_PATH`    | `saved_models/dnn_best.onnx`          | DNN model                  |
| `LSTM_MODEL_PATH`   | `saved_models/lstm_best.onnx`         | BiLSTM model               |
| `V2_MODEL_PATH`     | `saved_models/bilstm_v2.onnx`         | BiLSTM v2 model            |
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
