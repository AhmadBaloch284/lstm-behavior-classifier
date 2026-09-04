import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from data_loader import load_dataset, ACTIVITY_LABELS

st.set_page_config(page_title="Behavior Recognition Demo", layout="centered")

@st.cache_resource
def load_trained_model():
    return keras.models.load_model("lstm_behavior_model.keras")

@st.cache_data
def get_test_data():
    _, _, X_test, y_test = load_dataset()
    return X_test, y_test

model = load_trained_model()
X_test, y_test = get_test_data()

st.title("LSTM Behavior Recognition Demo")
st.write("Classifies human activity from smartphone sensor sequences (UCI HAR dataset).")

idx = st.slider("Select test sample index", 0, len(X_test) - 1, 0)

sequence = X_test[idx]
true_label = ACTIVITY_LABELS[y_test[idx]]

probs = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
pred_class = np.argmax(probs)
pred_label = ACTIVITY_LABELS[pred_class]
confidence = probs[pred_class]

col1, col2 = st.columns(2)
col1.metric("True Label", true_label)
col2.metric("Predicted Label", pred_label, f"{confidence:.1%} confidence")

st.subheader("Sensor Signal (Total Acceleration)")
fig, ax = plt.subplots()
ax.plot(sequence[:, 6], label="acc_x")
ax.plot(sequence[:, 7], label="acc_y")
ax.plot(sequence[:, 8], label="acc_z")
ax.set_xlabel("Timestep")
ax.set_ylabel("Acceleration")
ax.legend()
st.pyplot(fig)

st.subheader("Prediction Confidence per Class")
labels = [ACTIVITY_LABELS[i] for i in range(6)]
fig2, ax2 = plt.subplots()
ax2.barh(labels, probs)
ax2.set_xlabel("Probability")
st.pyplot(fig2)