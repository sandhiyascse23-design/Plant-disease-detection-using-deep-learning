Plant Disease Detection Using Deep Learning 🌱

Project Description

This project detects plant diseases from leaf images using Deep Learning and Convolutional Neural Networks (CNN). It helps identify healthy and diseased leaves.

Technologies Used

- Python
- TensorFlow
- Keras
- CNN
- NumPy
- Matplotlib

Python Program

import tensorflow as tf
from tensorflow.keras import layers, models

# Load Dataset
train_data = tf.keras.utils.image_dataset_from_directory(
    "dataset/train",
    image_size=(128, 128),
    batch_size=32
)

val_data = tf.keras.utils.image_dataset_from_directory(
    "dataset/validation",
    image_size=(128, 128),
    batch_size=32
)

# Build CNN Model
model = models.Sequential([
    layers.Rescaling(1./255),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(len(train_data.class_names),
                 activation='softmax')
])

# Compile Model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train Model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

# Save Model
model.save("plant_disease_model.keras")

print("Plant Disease Detection Completed!")


Project Features

- Plant leaf image classification.
- Healthy and diseased leaf identification.
- CNN-based disease detection.
- Deep learning model training.

Output

The trained model classifies plant leaf images into their respective disease categories.

Developed By

Sandhiya# Plant-disease-detection-using-deep-learning
A deep learning-based project to detect plant diseases from leaf images using Convolutional Neural Networks (CNN). It identifies healthy and diseased leaves, helping farmers detect plant diseases early and support better crop management.
