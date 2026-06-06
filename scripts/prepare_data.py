import os
import cv2
import numpy as np
import mediapipe as mp
import pandas as pd

# Paths
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
OUTPUT_X = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'X.npy'))
OUTPUT_Y = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'y.npy'))

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True,
                       max_num_hands=1,
                       min_detection_confidence=0.5)

X = []
y = []

# Optional CSV mapping file (class label per image)
csv_path = os.path.join(DATA_DIR, 'annotations.csv')
annotations = {}
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    for _, row in df.iterrows():
        annotations[row['filename']] = row['label']

# Walk through subfolders – each subfolder name is the class label
for label in os.listdir(DATA_DIR):
    label_path = os.path.join(DATA_DIR, label)
    if not os.path.isdir(label_path):
        continue
    for img_name in os.listdir(label_path):
        if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        img_path = os.path.join(label_path, img_name)
        image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        results = hands.process(image)
        if not results.multi_hand_landmarks:
            continue
        hand_landmarks = results.multi_hand_landmarks[0]
        # Normalized (x,y) coordinates for 21 points -> flattened 42 values + z (optional)
        flat = []
        for lm in hand_landmarks.landmark:
            flat.extend([lm.x, lm.y, lm.z])
        X.append(flat)
        # Use explicit annotation if present, otherwise folder name
        if img_name in annotations:
            y.append(annotations[img_name])
        else:
            y.append(label)

X = np.array(X, dtype=np.float32)
y = np.array(y)

# Ensure output directory exists
os.makedirs(os.path.dirname(OUTPUT_X), exist_ok=True)
np.save(OUTPUT_X, X)
np.save(OUTPUT_Y, y)
print(f"Saved {X.shape[0]} samples to {OUTPUT_X} and labels to {OUTPUT_Y}")
