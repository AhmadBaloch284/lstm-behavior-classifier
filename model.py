"""
model.py
Defines the LSTM-based sequence classifier for behavior/action recognition.
"""

from tensorflow import keras
from tensorflow.keras import layers


def build_model(input_shape=(128, 9), num_classes=6):
    """
    input_shape: (timesteps, num_sensor_channels) e.g. (128, 9)
    num_classes: number of activity classes e.g. 6
    """
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(32),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


if __name__ == "__main__":
    model = build_model()
    model.summary()