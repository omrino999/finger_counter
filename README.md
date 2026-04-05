# Finger Counter — OpenCV + MediaPipe

Real-time finger counting using MediaPipe Hand Landmarker and OpenCV.
Works on webcam live feed or pre-recorded videos.

## Setup

**Requirements:** Python 3.10+

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

The MediaPipe hand landmarker model (~8 MB) is downloaded automatically on first run.

## Usage

```bash
# Random video from the dataset
python main.py

# Specific video file
python main.py path/to/video.mp4

# Webcam
python main.py --webcam

# First dataset video instead of random
python main.py --no-random

# Disable ROI filter (useful for debugging)
python main.py --no-roi-filter

# Adjust smoothing window (default 5 frames)
python main.py --smooth 10
```

### Keyboard shortcuts (video mode)
| Key | Action |
|-----|--------|
| `q` | Quit |
| `r` | Random video |
| `n` | Next video |
| `p` | Previous video |

## Dataset

The app expects videos under `kaggleDS/files/`. Any folder structure of `.mp4 / .mov / .avi / .mkv / .webm / .m4v` files works.

## Project structure

```
├── main.py            # Entry point, video loop, keyboard nav
├── hand_detector.py   # MediaPipe Tasks wrapper (landmark detection)
├── finger_counter.py  # Finger counting logic (angle-based + tilt correction)
├── requirements.txt
└── models/            # Auto-created; holds hand_landmarker.task
```
