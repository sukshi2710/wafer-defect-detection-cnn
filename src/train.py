"""
Training & Evaluation Pipeline for Semiconductor Wafer Defect Detection CNN.

Features:
- Balanced class weight computation via sklearn.
- Callbacks: ModelCheckpoint, EarlyStopping, ReduceLROnPlateau.
- Automatic fallback to high-quality synthetic generation if LSWMD.pkl is missing.
- Publication-ready evaluation plots:
    * outputs/training_history.png (Dual-axis Loss and Accuracy curves)
    * outputs/confusion_matrix.png (Normalized heatmap with class names)
    * outputs/classification_report.txt (Precision, Recall, F1-score)
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras

from dataset import prepare_dataset, DEFECT_CLASSES
from model import build_wafer_cnn


def parse_args():
    parser = argparse.ArgumentParser(description="Train Wafer Defect Detection CNN")
    parser.add_argument("--epochs", type=int, default=18, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--data_path", type=str, default="data/LSWMD.pkl", help="Path to WM-811K dataset")
    parser.add_argument("--num_synthetic", type=int, default=4500, help="Number of synthetic samples if dataset missing")
    parser.add_argument("--model_save_path", type=str, default="models/wafer_cnn_best.keras", help="Path to save best model")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Directory for evaluation plots")
    return parser.parse_args()


def plot_training_history(history, save_path="outputs/training_history.png"):
    """
    Generates and saves dual-axis publication-ready training/validation curves.
    """
    epochs = range(1, len(history.history['loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    fig.patch.set_facecolor('#0f172a')
    
    for ax in (ax1, ax2):
        ax.set_facecolor('#1e293b')
        ax.tick_params(colors='#e2e8f0', labelsize=10)
        ax.xaxis.label.set_color('#e2e8f0')
        ax.yaxis.label.set_color('#e2e8f0')
        ax.title.set_color('#f8fafc')
        for spine in ax.spines.values():
            spine.set_color('#475569')
        ax.grid(True, linestyle='--', alpha=0.3, color='#94a3b8')

    # Accuracy Plot
    ax1.plot(epochs, history.history['accuracy'], 'o-', color='#38bdf8', linewidth=2.2, label='Train Accuracy')
    ax1.plot(epochs, history.history['val_accuracy'], 's-', color='#34d399', linewidth=2.2, label='Val Accuracy')
    ax1.set_title('Model Accuracy vs. Epochs', fontsize=13, fontweight='bold', pad=12)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Accuracy', fontsize=11)
    leg1 = ax1.legend(loc='lower right', facecolor='#1e293b', edgecolor='#475569', fontsize=10)
    for text in leg1.get_texts():
        text.set_color('#f8fafc')

    # Loss Plot
    ax2.plot(epochs, history.history['loss'], 'o-', color='#f43f5e', linewidth=2.2, label='Train Loss')
    ax2.plot(epochs, history.history['val_loss'], 's-', color='#fbbf24', linewidth=2.2, label='Val Loss')
    ax2.set_title('Categorical Crossentropy Loss vs. Epochs', fontsize=13, fontweight='bold', pad=12)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Loss', fontsize=11)
    leg2 = ax2.legend(loc='upper right', facecolor='#1e293b', edgecolor='#475569', fontsize=10)
    for text in leg2.get_texts():
        text.set_color('#f8fafc')

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    print(f"[Training] Saved training history plot to '{save_path}'")


def plot_confusion_matrix(y_true_idx, y_pred_idx, class_names, save_path="outputs/confusion_matrix.png"):
    """
    Generates and saves a normalized confusion matrix heatmap with counts and percentages.
    """
    cm = confusion_matrix(y_true_idx, y_pred_idx)
    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-12)

    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')

    # Formatted annotation labels: count and percentage
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Normalized Ratio'},
        ax=ax,
        linewidths=0.5,
        linecolor='#334155'
    )

    ax.tick_params(colors='#e2e8f0', labelsize=10)
    ax.xaxis.label.set_color('#e2e8f0')
    ax.yaxis.label.set_color('#e2e8f0')
    ax.title.set_color('#f8fafc')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    ax.set_title("Wafer Defect Classification Confusion Matrix", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Predicted Defect Class", fontsize=11, labelpad=10)
    ax.set_ylabel("True Ground-Truth Class", fontsize=11, labelpad=10)

    # Colorbar styling
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color='#e2e8f0')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='#e2e8f0')
    cbar.set_label('Normalized Ratio', color='#e2e8f0', fontsize=10)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    print(f"[Training] Saved confusion matrix heatmap to '{save_path}'")


def run_training_pipeline(args):
    """
    Main execution pipeline for model training and evaluation.
    """
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.model_save_path), exist_ok=True)

    print("=" * 70)
    print("  SEMICONDUCTOR WAFER DEFECT DETECTION: CNN TRAINING PIPELINE  ")
    print("=" * 70)

    # 1. Prepare Data
    X_train, y_train, X_val, y_val, X_test, y_test, class_names = prepare_dataset(
        data_path=args.data_path,
        num_synthetic=args.num_synthetic,
        img_size=(64, 64),
        augment=True
    )

    # 2. Compute Balanced Class Weights
    y_train_indices = np.argmax(y_train, axis=1)
    classes_present = np.unique(y_train_indices)
    raw_weights = compute_class_weight(
        class_weight='balanced',
        classes=classes_present,
        y=y_train_indices
    )
    class_weights_dict = {cls: float(weight) for cls, weight in zip(classes_present, raw_weights)}
    print(f"[Training] Computed balanced class weights for {len(class_weights_dict)} classes.")

    # 3. Build & Compile CNN Model
    model = build_wafer_cnn(
        input_shape=(64, 64, 3),
        num_classes=len(class_names),
        learning_rate=args.lr
    )
    model.summary()

    # 4. Setup Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=args.model_save_path,
            monitor='val_accuracy',
            mode='max',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            mode='min',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1
        )
    ]

    # 5. Model Training
    print(f"\n[Training] Starting CNN training for {args.epochs} epochs (batch size: {args.batch_size})...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights_dict,
        callbacks=callbacks,
        verbose=1
    )

    # 6. Save Training History Plot
    history_plot_path = os.path.join(args.output_dir, "training_history.png")
    plot_training_history(history, save_path=history_plot_path)

    # 7. Evaluate on Unseen Test Set
    print("\n[Evaluation] Evaluating best model on unseen test set...")
    best_model = keras.models.load_model(args.model_save_path)
    test_loss, test_acc = best_model.evaluate(X_test, y_test, verbose=0)
    print(f"[Evaluation] Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc * 100:.2f}%")

    # Predictions & Metrics
    y_test_pred_prob = best_model.predict(X_test, verbose=0)
    y_test_pred_idx = np.argmax(y_test_pred_prob, axis=1)
    y_test_true_idx = np.argmax(y_test, axis=1)

    # Save Confusion Matrix
    cm_plot_path = os.path.join(args.output_dir, "confusion_matrix.png")
    plot_confusion_matrix(y_test_true_idx, y_test_pred_idx, class_names, save_path=cm_plot_path)

    # Save Classification Report
    report_text = classification_report(
        y_test_true_idx,
        y_test_pred_idx,
        target_names=class_names,
        digits=4
    )
    report_path = os.path.join(args.output_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write("=" * 65 + "\n")
        f.write("  SEMICONDUCTOR WAFER DEFECT CLASSIFICATION REPORT  \n")
        f.write("=" * 65 + "\n\n")
        f.write(f"Test Accuracy: {test_acc * 100:.2f}%\n")
        f.write(f"Test Loss:     {test_loss:.4f}\n\n")
        f.write(report_text)
        f.write("\n" + "=" * 65 + "\n")

    print(f"[Evaluation] Saved classification report to '{report_path}'")
    print("\n" + report_text)
    print("\n[Complete] Pipeline finished successfully! Model saved at:", args.model_save_path)


if __name__ == "__main__":
    args = parse_args()
    run_training_pipeline(args)
