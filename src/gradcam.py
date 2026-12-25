"""
Grad-CAM (Gradient-weighted Class Activation Mapping) for Wafer Defect Detection.

Visualizes which spatial regions and defective dies in the wafer map triggered
the CNN's defect classification decision.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import cv2


def wafer_to_rgb(wafer_2d):
    """
    Renders a 2D integer wafer map {0, 1, 2} into a high-contrast publication-ready RGB image:
        0 (Blank / Outside wafer): Deep Dark Slate / Charcoal (RGB: [22, 27, 34])
        1 (Passing / Normal die): High-tech Emerald Green (RGB: [34, 197, 94])
        2 (Defective die): Vivid Crimson Red (RGB: [239, 68, 68])
        
    Parameters:
        wafer_2d (np.ndarray): Shape (H, W) with values {0, 1, 2}.
        
    Returns:
        np.ndarray: Shape (H, W, 3), dtype uint8.
    """
    h, w = wafer_2d.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Background (0)
    rgb[wafer_2d == 0] = [22, 27, 34]
    # Normal die (1)
    rgb[wafer_2d == 1] = [34, 197, 94]
    # Defective die (2)
    rgb[wafer_2d == 2] = [239, 68, 68]
    
    return rgb


def make_gradcam_heatmap(img_tensor, model, last_conv_layer_name="conv2d_2", pred_index=None):
    """
    Computes the 2D Grad-CAM heatmap for a given input wafer tensor.
    
    Parameters:
        img_tensor (np.ndarray or tf.Tensor): Shape (1, 64, 64, 3) one-hot encoded wafer.
        model (keras.Model): Trained Keras CNN model.
        last_conv_layer_name (str): Name of the target convolutional layer (default 'conv2d_2').
        pred_index (int): Optional target class index. If None, uses top predicted class.
        
    Returns:
        np.ndarray: 2D heatmap of shape (H_feat, W_feat) normalized in [0, 1].
    """
    # Build a gradient model mapping inputs to (last_conv_output, predictions)
    last_conv_layer = model.get_layer(last_conv_layer_name)
    grad_model = keras.models.Model(
        inputs=model.inputs,
        outputs=[last_conv_layer.output, model.output]
    )

    if not isinstance(img_tensor, tf.Tensor):
        img_tensor = tf.convert_to_tensor(img_tensor, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    # Compute gradient of class score with respect to feature maps
    grads = tape.gradient(class_channel, conv_outputs)

    # Global average pooling of gradients over spatial dimensions (H, W)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight the feature channels by the pooled gradients
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Apply ReLU (discard negative contributions) and normalize to [0, 1]
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    else:
        heatmap = tf.zeros_like(heatmap)

    return heatmap.numpy()


def overlay_gradcam(wafer_2d, heatmap, alpha=0.55, colormap=cv2.COLORMAP_JET):
    """
    Overlays a Grad-CAM heatmap onto the color-coded wafer map.
    Masks the blank outside region so attention is focused exclusively on the wafer disk.
    
    Parameters:
        wafer_2d (np.ndarray): 2D integer wafer map {0, 1, 2} of shape (H, W).
        heatmap (np.ndarray): 2D normalized float heatmap from `make_gradcam_heatmap`.
        alpha (float): Blend factor (0 = wafer only, 1 = heatmap only).
        colormap (int): OpenCV colormap enum (e.g. cv2.COLORMAP_JET, cv2.COLORMAP_INFERNO).
        
    Returns:
        np.ndarray: Superimposed RGB image of shape (H, W, 3), dtype uint8.
    """
    h, w = wafer_2d.shape
    base_rgb = wafer_to_rgb(wafer_2d)

    # Resize heatmap to match original wafer resolution
    resized_heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap_uint8 = np.uint8(255 * np.clip(resized_heatmap, 0.0, 1.0))

    # Apply colormap (OpenCV returns BGR, convert to RGB)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_heatmap_rgb = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)

    # Wafer mask: only dies inside the wafer (values 1 and 2)
    wafer_mask = (wafer_2d > 0)

    # Blend heatmap over wafer inside the active wafer disk
    superimposed = base_rgb.copy().astype(np.float32)
    superimposed[wafer_mask] = (
        alpha * colored_heatmap_rgb[wafer_mask].astype(np.float32) +
        (1.0 - alpha) * base_rgb[wafer_mask].astype(np.float32)
    )

    # Outside the wafer disk remains the crisp background
    superimposed[~wafer_mask] = base_rgb[~wafer_mask]

    return np.uint8(np.clip(superimposed, 0, 255))
