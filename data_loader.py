"""
data_loader.py
Loads the UCI HAR dataset (train/test inertial signal sequences + labels).
"""

import numpy as np

SIGNALS = [
    'body_acc_x', 'body_acc_y', 'body_acc_z',
    'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
    'total_acc_x', 'total_acc_y', 'total_acc_z'
]

ACTIVITY_LABELS = {
    0: "WALKING",
    1: "WALKING_UPSTAIRS",
    2: "WALKING_DOWNSTAIRS",
    3: "SITTING",
    4: "STANDING",
    5: "LAYING"
}


def load_signals(data_dir, split):
    """Load all 9 inertial signal files for a given split ('train' or 'test')."""
    data = []
    for sig in SIGNALS:
        file_path = f"{data_dir}/{split}/Inertial Signals/{sig}_{split}.txt"
        data.append(np.loadtxt(file_path))
    # shape: (9, samples, 128) -> transpose to (samples, 128, 9)
    return np.transpose(np.array(data), (1, 2, 0))


def load_labels(data_dir, split):
    """Load activity labels for a given split, converted to 0-indexed."""
    file_path = f"{data_dir}/{split}/y_{split}.txt"
    return np.loadtxt(file_path).astype(int) - 1


def load_dataset(data_dir="data/UCI HAR Dataset"):
    """Load full train/test sequences and labels."""
    X_train = load_signals(data_dir, "train")
    y_train = load_labels(data_dir, "train")
    X_test = load_signals(data_dir, "test")
    y_test = load_labels(data_dir, "test")
    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_dataset()

    print("Train X shape:", X_train.shape)   # expect (7352, 128, 9)
    print("Train y shape:", y_train.shape)   # expect (7352,)
    print("Test  X shape:", X_test.shape)    # expect (2947, 128, 9)
    print("Test  y shape:", y_test.shape)    # expect (2947,)

    print("\nLabel distribution (train):")
    unique, counts = np.unique(y_train, return_counts=True)
    for label_id, count in zip(unique, counts):
        print(f"  {ACTIVITY_LABELS[label_id]}: {count}")