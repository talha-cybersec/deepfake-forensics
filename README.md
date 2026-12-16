# Deepfake & AI-Voice Forensics Detector (Multimodal)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-models-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-web%20app-F97316?style=flat)
![Runs on](https://img.shields.io/badge/runs%20on-a%20normal%20laptop%20(CPU)-2EA44F?style=flat)

Detects manipulated video, swapped/reenacted faces and AI-cloned voices, and shows *where*
in a clip the manipulation is.

**Course:** CS-344 Artificial Intelligence, BS Cyber Security, Air University Islamabad  
**Team:** Muhammad Talha, Haseeb Ahsan, Muhammad Ali  
**Full report:** [docs/Project_Report.pdf](docs/Project_Report.pdf)

| A video with a manipulated face | Two people, a real video |
|---|---|
| ![Likely manipulated](docs/images/app_fake_video.png) | ![No manipulation detected](docs/images/app_two_people.png) |

Faces are blurred in these screenshots on purpose.

## Results

| Test | Result |
|---|---|
| Final verdict (face + voice + lip-sync) on 5,000 unseen LAV-DF videos | AUC 0.9995, 99.2 % accuracy |
| Voice detector on In-the-Wild (real-world voices) | EER 1.0 %, AUC 0.998 |
| Face detector on LAV-DF face fakes | AUC 0.986 |
| Lip-reading sync model | AUC 0.93 (0.52 with the lips blacked out, as it should be) |

## Run it on your PC

The trained models are included, so you do not need to train anything. You need about 5 GB of
free space and Python 3.11. No graphics card is needed.

### Windows

1. Install [Python 3.11](https://www.python.org/downloads/release/python-3119/) and tick
   **Add python.exe to PATH**.
2. Get the project: `git clone https://github.com/talha-cybersec/deepfake-forensics.git`
   (about 700 MB), or press **Code > Download ZIP** and extract it.
3. Double-click **`SETUP.bat`** once. It installs the packages (10-15 minutes, needs internet).
4. Double-click **`RUN_APP.bat`**. The app opens at http://127.0.0.1:7860.

### Linux / macOS

```bash
git clone https://github.com/talha-cybersec/deepfake-forensics.git
cd deepfake-forensics
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-app.txt     # macOS: remove "+cpu" from the three torch lines first
python app/app.py
```

Upload a video and press **Analyse video**. You get a verdict with confidence, the evidence from
each detector (face, voice, lip-sync), a timeline of the suspicious seconds, face heatmaps and a
PDF report.

The voice model is 632 MB and GitHub allows 100 MB per file, so it is stored in 7 parts in
`models/voice_parts/`. The app joins and checks them by itself on the first start.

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

## Train it again (optional)

Only needed if you want to repeat the training. It was done on Kaggle GPUs with the notebooks in
`notebooks/`, in the order `dff-01` to `dff-13`.

### Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# install PyTorch for your CUDA from pytorch.org first, then:
pip install -r requirements.txt && pip install -e .
python scripts/check_env.py
```

### Get the data
| Dataset | Role | Command |
|---|---|---|
| LAV-DF | audio-visual training + segment localisation | `python scripts/download_lavdf.py` (accept terms on HF first) |
| In-the-Wild | real-world voice test set | `bash scripts/download_audio.sh itw` |
| ASVspoof 2019 LA | voice training set | `bash scripts/download_audio.sh asvspoof` |
| DFDC | face-swap video training | see the top of `scripts/dfdc_prepare.sh` |

Then: `python scripts/build_manifests.py --check-files`

## Multi-person mode (version 2)

Every face in the video is tracked (Person 1, 2, ... numbered left to right) and checked on its
own; the app shows a card per person and a "who is speaking" lane under the timeline.

* **Face check** runs for every face of 40 px or more.
* **Who is speaking** is decided frame by frame. Speech without a visible speaker is treated as
  an off-screen voice (e.g. the person filming) and is not counted as a lip-sync fake; two
  people talking at once is marked uncertain, not fake.
* **Lip-reading sync model** (`scripts/train_syncnet.py`, notebook `notebooks/dff-13-syncnet.ipynb`):
  a check showed the first lip-sync model gives the same output for real mouths, black images
  or noise, i.e. it learned edits in the *sound* and never read the lips. The new model is
  trained on real videos only to find which time offset of the sound belongs to the lips, so
  it has to read them (its training log also reports the accuracy with the lips blacked out,
  which must stay at chance). The trained `syncnet.pt` and the refitted `fusion_model.json` are
  already in `models/`; if `syncnet.pt` is removed, the app falls back to the first model plus a
  mouth-movement check.
* Test set for this mode: `python scripts/multiperson_tests.py --make --run` (needs the demo clips
  in `demo/`, see below).

Known limits: a person who leaves the picture (or the camera pans away) and comes back may
get a new number; very small faces (< 80 px) are not lip-read.

## Folder layout

| Folder | What is inside |
|---|---|
| `app/` | the web app (`RUN_APP.bat` starts it) |
| `src/dff/` | the detector code (face, voice, lip-sync, fusion, multi-person, report) |
| `scripts/` | data preparation, training, evaluation and test scripts |
| `configs/` | dataset paths |
| `models/` | the trained models used by the app; `v1_backup/` is the fusion from version 1 |
| `notebooks/` | the Kaggle notebooks used for training (`dff-01` to `dff-13`) |
| `demo/` | `demo_guide.csv`: the LAV-DF test clips we used for the demo and the expected result |
| `docs/` | project report (PDF and Word), proposal, demo guide and result files |
| `data/` | made by the download scripts when you train (not in the repository) |

The demo videos are not in the repository because they come from the LAV-DF dataset. Any video of a
person talking works, or pick the same clips again with `notebooks/dff-12-demo-videos.ipynb`.

## Limits

* Scores are high on LAV-DF because the models were trained on the same kind of fakes. New deepfake
  methods, heavy music, crowd noise and strong compression are harder.
* The result is evidence from models, **not proof**. Do not use it to accuse anyone.

## Data, credits and use

No dataset videos, voices or faces are included. Please get the datasets from their owners and accept
their terms: [LAV-DF](https://github.com/ControlNet/LAV-DF),
[MAVOS-DD](https://huggingface.co/datasets/unibuc-cs/MAVOS-DD), ASVspoof 2019 LA and In-the-Wild.
LAV-DF and MAVOS-DD allow **non-commercial use only**, so use the trained models for study and
research only.
