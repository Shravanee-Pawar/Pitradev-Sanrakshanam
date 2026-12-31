# Expecto Patronum Wand Tracker

Renders a live virtual wand in your hand and casts **EXPECTO PATRONUM!** whenever you flick or slash your wand fast. Uses MediaPipe's pretrained Pose Landmarker to track your shoulders, elbows, and hands, with EMA smoothing and jitter filtering so holding still never triggers false casts.

## Run

Use **Python 3.12** (or Python 3.13 as tested on Windows). From this folder:

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python dab_tracking.py