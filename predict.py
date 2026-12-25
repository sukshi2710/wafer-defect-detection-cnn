"""
Interactive CLI Prediction & Model Inspection Script.

Allows immediate command-line testing of the trained Keras CNN model on any wafer defect pattern,
printing real-time predictions, probabilities, and generating visual Grad-CAM proof.

Usage Examples:
    python predict.py --pattern Scratch
    python predict.py --pattern Center
    python predict.py --pattern Donut
    python predict.py --pattern Edge-Ring
    python predict.py --pattern random
"""

import sys
import os
import argparse
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import tensorflow as tf
from dataset import DEFECT_CLASSES, generate_single_synthetic_wafer, one_hot_encode_wafers
from gradcam import wafer_to_rgb, make_gradcam_heatmap, overlay_gradcam


def parse_args():
    parser = argparse.ArgumentParser(description="Test Wafer Defect Detection CNN Model")
    parser.add_argument(
        "--pattern",
        type=str,
        default="Scratch",
        help=f"Pattern to synthesize: {DEFECT_CLASSES} or 'random'"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for wafer variation"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(BASE_DIR / "models" / "wafer_cnn_best.keras"),
        help="Path to trained model file"
    )
    parser.add_argument(
        "--save_plot",
        type=str,
        default=str(BASE_DIR / "outputs" / "demo_prediction.png"),
        help="Path to save diagnostic visualization"
    )
    return parser.parse_args()


def print_ascii_wafer(wafer_2d, step=2):
    """Prints a downsampled ASCII representation of the 64x64 wafer in the console."""
    symbols = {0: " ", 1: ".", 2: "#"}
    print("\nWafer Map ASCII Representation ( # = Defect, . = Normal Die, ' ' = Blank ):")
    print("-" * (wafer_2d.shape[1] // step + 2))
    for r in range(0, wafer_2d.shape[0], step):
        row_str = "|"
        for c in range(0, wafer_2d.shape[1], step):
            row_str += symbols.get(wafer_2d[r, c], " ")
        row_str += "|"
        print(row_str)
    print("-" * (wafer_2d.shape[1] // step + 2))


def main():
    args = parse_args()
    print("=" * 70)
    print("  SEMICONDUCTOR WAFER DEFECT DETECTION: LIVE MODEL INFERENCE  ")
    print("=" * 70)

    # 1. Verify and Load Model
    if not os.path.exists(args.model_path):
        print(f"[Error] Model checkpoint not found at '{args.model_path}'.")
        print("Please run `python src/train.py` first to train the CNN.")
        sys.exit(1)

    print(f"[1/4] Loading trained TensorFlow model from: {args.model_path}")
    model = tf.keras.models.load_model(args.model_path)
    print(f"      Model loaded successfully! (Architecture: {model.name}, Parameters: {model.count_params():,})")

    # 2. Select Pattern and Generate Wafer
    pattern = args.pattern
    if pattern.lower() == "random":
        rng = np.random.RandomState(args.seed)
        pattern = rng.choice(DEFECT_CLASSES)
    elif pattern not in DEFECT_CLASSES:
        print(f"[Warning] Unknown pattern '{pattern}'. Available: {DEFECT_CLASSES}. Defaulting to 'Scratch'.")
        pattern = "Scratch"

    seed = args.seed if args.seed is not None else np.random.randint(1, 100000)
    print(f"[2/4] Synthesizing wafer for pattern: '{pattern}' (Seed: {seed})...")
    wafer = generate_single_synthetic_wafer(pattern, img_size=(64, 64), seed=seed)

    # Wafer stats
    total_dies = int(np.sum(wafer > 0))
    defective_dies = int(np.sum(wafer == 2))
    normal_dies = int(np.sum(wafer == 1))
    defect_pct = (defective_dies / total_dies) * 100

    print(f"      Active Dies: {total_dies} | Normal: {normal_dies} | Defective: {defective_dies} ({defect_pct:.2f}% defect rate)")
    print_ascii_wafer(wafer)

    # 3. Preprocess and Run Deep Learning Inference
    print("\n[3/4] Running CNN inference...")
    one_hot = one_hot_encode_wafers(wafer)
    batch_input = np.expand_dims(one_hot, axis=0)

    probs = model.predict(batch_input, verbose=0)[0]
    top_idx = int(np.argmax(probs))
    pred_class = DEFECT_CLASSES[top_idx]
    confidence = probs[top_idx]

    print("\n" + "=" * 55)
    print(f"  PREDICTION RESULT: {pred_class} (Confidence: {confidence * 100:.2f}%)")
    print("=" * 55)
    print(f"  Ground-Truth Input Pattern: {pattern}")
    match_str = "[CORRECT PREDICTION]" if pred_class == pattern else "[MISMATCH]"
    print(f"  Status:                     {match_str}")
    print("-" * 55)
    print("  Full Probability Distribution Across All 9 Classes:")
    for i, (cls_name, p) in enumerate(zip(DEFECT_CLASSES, probs)):
        bar_len = int(round(p * 30))
        bar = "#" * bar_len + "-" * (30 - bar_len)
        marker = " <== TOP PREDICTION" if i == top_idx else ""
        print(f"   {cls_name:<10} [{bar}] {p * 100:6.2f}%{marker}")
    print("-" * 55)

    # 4. Generate Grad-CAM Heatmap
    print("\n[4/4] Computing Grad-CAM spatial explainability heatmap targeting layer 'conv2d_2'...")
    heatmap = make_gradcam_heatmap(batch_input, model, last_conv_layer_name="conv2d_2", pred_index=top_idx)
    overlay = overlay_gradcam(wafer, heatmap, alpha=0.55)

    # Save diagnostic visualization
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5), dpi=200)
    fig.patch.set_facecolor('#0f172a')

    for ax in (ax1, ax2, ax3):
        ax.set_facecolor('#1e293b')
        ax.tick_params(colors='#e2e8f0')

    # Subplot 1: Original Wafer
    ax1.imshow(wafer_to_rgb(wafer))
    ax1.set_title(f"Original Wafer Map\n(Ground Truth: {pattern})", color='#f8fafc', fontsize=11, fontweight='bold')
    ax1.axis('off')

    # Subplot 2: Grad-CAM Overlay
    ax2.imshow(overlay)
    ax2.set_title(f"Grad-CAM Attribution Overlay\n(Target: {pred_class})", color='#f8fafc', fontsize=11, fontweight='bold')
    ax2.axis('off')

    # Subplot 3: Confidence Bars
    y_pos = np.arange(len(DEFECT_CLASSES))
    colors = ['#38bdf8' if c != pred_class else '#f43f5e' for c in DEFECT_CLASSES]
    bars = ax3.barh(y_pos, probs, color=colors, height=0.6, edgecolor='#334155')
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(DEFECT_CLASSES, color='#e2e8f0', fontsize=9)
    ax3.set_xlim(0, 1.05)
    ax3.set_title(f"CNN Predictions (Top: {pred_class} {confidence*100:.1f}%)", color='#f8fafc', fontsize=11, fontweight='bold')
    ax3.xaxis.grid(True, linestyle='--', alpha=0.3, color='#94a3b8')
    for spine in ax3.spines.values():
        spine.set_color('#475569')

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.save_plot), exist_ok=True)
    plt.savefig(args.save_plot, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()

    print(f"[Done] Diagnostic visualization saved to: '{args.save_plot}'")
    print("=" * 70)


if __name__ == "__main__":
    main()
