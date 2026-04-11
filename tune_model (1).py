"""
Real-time Face Mask Detection System Based on MobileNetV2 and OpenCV

This script implements hyperparameter tuning for a face mask detection model using MobileNetV2 as the base model.
It uses Keras Tuner to search for optimal hyperparameters (e.g., dense layer units, L2 regularization, dropout rate,
and learning rate) to maximize validation accuracy. The dataset consists of images categorized as "with_mask" and
"without_mask," which are preprocessed and augmented for training.
"""

import numpy as np
import os
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.regularizers import l2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from keras_tuner import RandomSearch

# Defining dataset directory and categories
data_dir = "dataset"
categories = ["with_mask", "without_mask"]
data = []
labels = []

# Loading and preprocessing images from the dataset
for category in categories:
    path = os.path.join(data_dir, category)
    for img in os.listdir(path):
        img_path = os.path.join(path, img)
        try:
            image = load_img(img_path, target_size=(224, 224))
            image = img_to_array(image)
            image = preprocess_input(image)
            data.append(image)
            labels.append(0 if category == "with_mask" else 1)
        except:
            print(f"Skipped invalid image file: {img_path}")

# Data and labels convertion to numpy arrays
data = np.array(data, dtype="float32")
labels = to_categorical(labels)

# Dataset splitting into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, stratify=labels)

# Data augmentation
aug = ImageDataGenerator(
    rotation_range=30,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode="nearest"
)

def build_model(hp):
    """
    Build a MobileNetV2-based model with tunable hyperparameters.

    Arguments:
        hp: HyperParameters object from Keras Tuner for tuning model parameters.

    Returns:
        Model: Compiled Keras model with MobileNetV2 base and custom head.
    """
    # MobileNetV2 base initialization
    base_model = MobileNetV2(weights="imagenet", include_top=False, input_tensor=Input(shape=(224, 224, 3)))
    for layer in base_model.layers[:-20]:
        layer.trainable = False

    # Model head building
    head_model = base_model.output
    head_model = AveragePooling2D(pool_size=(7, 7))(head_model)
    head_model = Flatten()(head_model)
    head_model = Dense(
        units=hp.Int('units', min_value=64, max_value=256, step=32),
        activation='relu',
        kernel_regularizer=l2(hp.Choice('l2', [1e-2, 1e-3, 1e-4]))
    )(head_model)
    head_model = Dropout(hp.Float('dropout', min_value=0.3, max_value=0.6, step=0.1))(head_model)
    head_model = Dense(2, activation='softmax')(head_model)

    # Model creation and compliation
    model = Model(inputs=base_model.input, outputs=head_model)
    model.compile(
        optimizer=Adam(learning_rate=hp.Choice('lr', [1e-2, 1e-3, 1e-4, 1e-5])),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

# RandomSearch tuner initialization
tuner = RandomSearch(
    build_model,
    objective='val_accuracy',
    max_trials=10,
    executions_per_trial=1,
    directory='tuner_results',
    project_name='mask_detector_tuning'
)

# Search space summary display
tuner.search_space_summary()

# Performance of hyperparameter search
tuner.search(
    aug.flow(x_train, y_train, batch_size=32),
    validation_data=(x_test, y_test),
    steps_per_epoch=len(x_train) // 32,
    epochs=10,
    verbose=2
)

# Displaying the best hyperparameters
best_hps = tuner.get_best_hyperparameters(1)[0]
print("\nBest Hyperparameters Found:")
print(f"Dense Layer Units: {best_hps.get('units')}")
print(f"L2 Regularization: {best_hps.get('l2')}")
print(f"Dropout Rate: {best_hps.get('dropout')}")
print(f"Learning Rate: {best_hps.get('lr')}")
