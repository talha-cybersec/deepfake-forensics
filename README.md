# Deepfake & AI-Voice Forensics Detector (Multimodal)

Detects manipulated video, swapped/reenacted faces and AI-cloned voices, and shows *where*
in a clip the manipulation is.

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
