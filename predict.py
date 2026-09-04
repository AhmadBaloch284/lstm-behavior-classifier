"""
predict.py
Runs inference on a single test sequence and prints the predicted activity.
"""

import numpy as np
from tensorflow import keras
from data_loader import load_dataset, ACTIVITY_LABELS

def predict_sequence(model, sequence):
    """sequence: shape (128, 9)"""
    sequence = np.expand_dims(sequence, axis=0)  # (1, 128, 9)
    probs = model.predict(sequence, verbose=0)[0]
    pred_class = np.argmax(probs)
    return ACTIVITY_LABELS[pred_class], probs[pred_class]

def main():
    _, _, X_test, y_test = load_dataset()
    model = keras.models.load_model("lstm_behavior_model.keras")

    # Demo: predict on 5 random test samples
    rng = np.random.default_rng(seed=42)
    indices = rng.choice(len(X_test), size=5, replace=False)

    for i in indices:
        true_label = ACTIVITY_LABELS[y_test[i]]
        pred_label, confidence = predict_sequence(model, X_test[i])
        match = "✓" if pred_label == true_label else "✗"
        print(f"{match} True: {true_label:20s} | Predicted: {pred_label:20s} | Confidence: {confidence:.2%}")

if __name__ == "__main__":
    main()