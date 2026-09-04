# LSTM-Based Human Activity Recognition (Behavior Sequence Classifier)

## Overview
An LSTM-based deep learning model that classifies human activities (walking, walking upstairs/downstairs, sitting, standing, laying) from smartphone accelerometer and gyroscope sensor sequences. Extends prior CNN-based image classification work into temporal/sequence modeling for behavior recognition.

## Dataset
UCI HAR (Human Activity Recognition Using Smartphones) Dataset — 10,299 sequences from 30 subjects, each a 128-timestep window across 9 sensor channels (3-axis body acceleration, 3-axis gyroscope, 3-axis total acceleration).

## Approach
- Loaded and structured raw inertial signal sequences into (samples, 128, 9) tensors
- Built a 2-layer LSTM classifier (LSTM(64) → Dropout → LSTM(32) → Dropout → Dense(32) → Dense(6, softmax)) in TensorFlow/Keras
- Trained for 20 epochs with a 90/10 train/validation split
- Evaluated on a held-out test set using accuracy, confusion matrix, and per-class precision/recall/F1

## Results
- **Test Accuracy: 91.35%**
- Near-perfect classification (93–99% precision/recall) on all locomotion activities (walking, walking upstairs/downstairs) and laying
- Main confusion is between SITTING and STANDING (81–83% precision/recall) — expected, since both are static poses with very similar accelerometer/gyroscope signatures

## Tech Stack
Python, TensorFlow/Keras, NumPy, scikit-learn, matplotlib

## Project Structure