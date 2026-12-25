"""
Convolutional Neural Network Architecture for Semiconductor Wafer Defect Detection.

Architecture:
- Input: (64, 64, 3) representing [Blank, Normal Die, Defective Die]
- Block 1: Conv2D(32, 3x3) -> BatchNorm -> MaxPool2D(2x2)
- Block 2: Conv2D(64, 3x3) -> BatchNorm -> MaxPool2D(2x2)
- Block 3: Conv2D(128, 3x3) -> BatchNorm -> MaxPool2D(2x2)
- Head: GlobalAveragePooling2D -> Dense(128, relu) -> Dropout(0.4) -> Dense(9, softmax)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_wafer_cnn(input_shape=(64, 64, 3), num_classes=9, learning_rate=1e-3):
    """
    Constructs and compiles the lightweight 3-block Wafer CNN model.
    
    Parameters:
        input_shape (tuple): Spatial and channel dimensions (H, W, C).
        num_classes (int): Number of defect classes (default 9).
        learning_rate (float): Initial learning rate for Adam optimizer.
        
    Returns:
        keras.Model: Compiled Keras model instance.
    """
    inputs = keras.Input(shape=input_shape, name="wafer_input")
    
    # ------------------ Block 1 ------------------
    x = layers.Conv2D(
        filters=32,
        kernel_size=(3, 3),
        padding="same",
        activation="relu",
        name="conv2d_0"
    )(inputs)
    x = layers.BatchNormalization(name="bn_0")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_0")(x)
    
    # ------------------ Block 2 ------------------
    x = layers.Conv2D(
        filters=64,
        kernel_size=(3, 3),
        padding="same",
        activation="relu",
        name="conv2d_1"
    )(x)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_1")(x)
    
    # ------------------ Block 3 ------------------
    # Target layer for Grad-CAM explainability
    x = layers.Conv2D(
        filters=128,
        kernel_size=(3, 3),
        padding="same",
        activation="relu",
        name="conv2d_2"
    )(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_2")(x)
    
    # ------------- Classification Head ------------
    # GlobalAveragePooling2D replaces Flatten, significantly reducing parameters
    # and preventing spatial overfitting while maintaining structural sensitivity.
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="dense_128")(x)
    x = layers.Dropout(0.4, name="dropout_0.4")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name="WaferDefectCNN")
    
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    return model


if __name__ == "__main__":
    cnn = build_wafer_cnn()
    cnn.summary()
