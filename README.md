# Deepfake & AI-Voice Forensics Detector (Multimodal)

Detects manipulated video, swapped/reenacted faces and AI-cloned voices, and shows *where*
in a clip the manipulation is.

## Run the app (Windows laptop)
1. Put the trained model files in a folder called `models` inside this project
   (`voice.pt`, `face.pt`, `face_temporal.pt`, `lipsync.pt`, `fusion_model.json`, `yunet.onnx`).
2. Double-click **`app\run_app.bat`** (or: `.venv\Scripts\activate` then `python app\app.py`).
3. The app opens in your browser at http://127.0.0.1:7860. Upload a video and press **Analyse video**.

What you get: a verdict with confidence, the evidence from each detector (face, voice,
lip-sync), a timeline of the suspicious seconds, face heatmaps and a PDF report.

## How it works
| Detector | Model | Trained on |
|---|---|---|
| Face | EfficientNet-B4 per frame + transformer over time | LAV-DF + MAVOS-DD (train split) |
| Voice | wav2vec 2.0 XLS-R (300M) + frame & clip heads | ASVspoof 2019 LA + LAV-DF + In-the-Wild (train speakers) |
| Lip-sync | 3D/2D CNN on mouth crops + audio CNN + BiGRU | LAV-DF (+ shifted-audio negatives) |
| Fusion | logistic regression (clip) + per-frame fusion -> segments | LAV-DF test, 5-fold grouped CV |

Pipeline steps (each a script in `scripts/`): `build_manifests` -> `extract_faces` ->
`extract_audio` -> `train_audio`/`eval_audio` -> `train_face`/`face_temporal` ->
`extract_mouths`/`train_lipsync` -> `run_fusion` -> `export_models` ->
`eval_mavos` (cross-dataset) and `eval_robustness` (compression).

## Setup (once per teammate)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# install PyTorch for your CUDA from pytorch.org first, then:
pip install -r requirements.txt && pip install -e .
python scripts/check_env.py
```

## Step 1: get the data
| Dataset | Role | Command |
|---|---|---|
| LAV-DF | audio-visual training + segment localisation | `python scripts/download_lavdf.py` (accept terms on HF first) |
| In-the-Wild | real-world voice test set | `bash scripts/download_audio.sh itw` |
| ASVspoof 2019 LA | voice training set | `bash scripts/download_audio.sh asvspoof` |
| DFDC | face-swap video training | see the top of `scripts/dfdc_prepare.sh` |

Then: `python scripts/build_manifests.py --check-files`

## Layout
```
configs/        paths and (later) training configs
scripts/        command-line entry points
src/dff/data/   dataset parsing -> data/manifests/*.csv (one shared format)
data/           raw datasets, manifests, extracted faces/audio (git-ignored)
```
