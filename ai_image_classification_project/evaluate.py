"""
evaluate.py - Evaluate saved model on CIFAR-10 test set
Usage: python evaluate.py
"""
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

(x_train, y_train), (x_test, y_test) = cifar10.load_data()
x_test = x_test.astype("float32")/255.0
y_test = y_test.flatten()

model = tf.keras.models.load_model("model.h5")
loss, acc = model.evaluate(x_test, y_test, verbose=1)
print(f"Test loss: {loss:.4f}, Test acc: {acc:.4f}")

y_pred = model.predict(x_test, verbose=0)
y_pred = y_pred.argmax(axis=1)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
