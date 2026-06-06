# Hand Gesture Recognition System

This repository implements a real‑time hand‑gesture recognition system that maps custom hand gestures to PC control actions (mouse movement, clicks, volume, media playback, window management, etc.).

## Directory Structure
```
gesture_recognition/
├─ data/                # Place your gesture images here (subfolders per class)
├─ models/              # Trained TensorFlow model (`gesture_cnn.h5`)
├─ scripts/             # Data preparation, training, and real‑time inference
│   ├─ prepare_data.py
│   ├─ train_model.py
│   └─ real_time.py
├─ app/                 # Flask web UI and action handlers
│   ├─ server.py
│   └─ actions.py
├─ requirements.txt
└─ README.md
```

## Quick Start
1. Install dependencies:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Prepare your image dataset under `data/` (each class in its own folder).
3. Run the data‑preparation script:
   ```
   python scripts/prepare_data.py
   ```
4. Train the model:
   ```
   python scripts/train_model.py
   ```
5. Start the Flask UI and real‑time loop:
   ```
   python app/server.py
   ```
   Open `http://127.0.0.1:5000/` in a browser to see the live video feed.

The system will detect gestures and execute the mapped PC functions using `pyautogui`.
