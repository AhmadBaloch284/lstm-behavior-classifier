"""
train.py
Trains the LSTM behavior classifier on the UCI HAR dataset.
"""

import numpy as np
from data_loader import load_dataset
from model import build_model

def main():
    X_train, y_train, X_test, y_test = load_dataset()

    model = build_model(input_shape=(128, 9), num_classes=6)
    model.summary()

    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=20,
        batch_size=64,
        verbose=1
    )

    # Save the trained model for later use in evaluate.py / predict.py
    model.save("lstm_behavior_model.keras")
    print("\nModel saved as lstm_behavior_model.keras")

    # Quick test-set check
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f}")
    print(f"Test loss: {test_loss:.4f}")

if __name__ == "__main__":
    main()