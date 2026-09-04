"""
evaluate.py
Evaluates the trained LSTM model: confusion matrix + classification report.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from tensorflow import keras

from data_loader import load_dataset, ACTIVITY_LABELS

def main():
    _, _, X_test, y_test = load_dataset()

    model = keras.models.load_model("lstm_behavior_model.keras")

    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    class_names = [ACTIVITY_LABELS[i] for i in range(6)]

    print("Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=class_names))

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(xticks_rotation=45, cmap="Blues")
    plt.title("Confusion Matrix - LSTM Behavior Classifier")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    print("\nConfusion matrix saved as confusion_matrix.png")
    plt.show()

if __name__ == "__main__":
    main()