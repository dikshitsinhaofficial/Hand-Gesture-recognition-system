import os
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# Paths
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models'))
X_PATH = os.path.join(DATA_DIR, 'X.npy')
Y_PATH = os.path.join(DATA_DIR, 'y.npy')
MODEL_PATH = os.path.join(DATA_DIR, 'gesture_cnn.h5')

# Load data
X = np.load(X_PATH)
y = np.load(Y_PATH)

# Encode labels
le = LabelEncoder()
y_enc = le.fit_transform(y)
num_classes = len(le.classes_)

y_onehot = tf.keras.utils.to_categorical(y_enc, num_classes)

# Simple dense network (suitable for 63‑dim input)
model = Sequential([
    Dense(128, activation='relu', input_shape=(X.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(X, y_onehot, epochs=30, batch_size=32, validation_split=0.2)

# Save model and label encoder
model.save(MODEL_PATH)
# Save label encoder classes for inference
np.save(os.path.join(DATA_DIR, 'label_classes.npy'), le.classes_)

print(f"Model saved to {MODEL_PATH}")
print(f"Classes: {le.classes_}")
