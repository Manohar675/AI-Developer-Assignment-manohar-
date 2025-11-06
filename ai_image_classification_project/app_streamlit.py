"""
app_streamlit.py - Simple Streamlit app for uploading and predicting images
Usage: streamlit run app_streamlit.py
"""
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.title("AI Image Classifier - CIFAR-10")
st.write("Upload an image and the model will predict one of the CIFAR-10 classes.")

model = tf.keras.models.load_model("model.h5")
class_names = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']

uploaded_file = st.file_uploader("Choose an image...", type=["jpg","png","jpeg"])
if uploaded_file:
    img = Image.open(uploaded_file).convert('RGB')
    img = img.resize((32,32))
    st.image(img, caption='Uploaded Image', use_column_width=False)
    x = np.array(img).astype('float32')/255.0
    x = np.expand_dims(x, axis=0)
    preds = model.predict(x)
    idx = int(preds.argmax())
    st.write(f"Prediction: {class_names[idx]} (confidence: {preds[0][idx]:.3f})")
