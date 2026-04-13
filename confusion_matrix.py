"""
Generate confusion matrix and classification metrics for the trained model.

Usage:
    python confusion_matrix.py --data ./data_faces --model best_model.pth

Output:
    - Confusion matrix visualization
    - Accuracy, Precision, Recall, F1-score
"""

import argparse
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, classification_report

from model import LightweightDeepfakeDetector
from dataset import PreprocessedDataset
from torch.utils.data import DataLoader


def predict_all(model, loader, device):
    """Run model on entire dataset, return predictions and labels."""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for frames, labels in loader:
            frames = frames.to(device)
            logits = model(frames)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels)


def plot_confusion_matrix(cm, class_names=['Real', 'Fake'], save_path='confusion_matrix.png'):
    """Plot and save confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)

    # Labels
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names,
           yticklabels=class_names,
           ylabel='True label',
           xlabel='Predicted label')

    # Text annotations
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > cm.max() / 2 else "black",
                   fontsize=14, fontweight='bold')

    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Confusion matrix saved to: {save_path}")
    plt.show()


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    # Load model
    model = LightweightDeepfakeDetector().to(device)
    checkpoint = torch.load(args.model, map_location=device)

    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    print(f"Model loaded from: {args.model}\n")

    # Load test set
    test_set = PreprocessedDataset(f"{args.data}/test", num_frames=4, augment=False)
    test_loader = DataLoader(test_set, batch_size=args.batch, shuffle=False, num_workers=4)

    print(f"Test samples: {len(test_set)}\n")

    # Get predictions
    print("Running inference on test set...")
    preds, labels = predict_all(model, test_loader, device)

    # Compute metrics
    cm = confusion_matrix(labels, preds)
    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds)
    rec = recall_score(labels, preds)
    f1 = f1_score(labels, preds)

    # Print results
    print("\n" + "="*50)
    print("CLASSIFICATION METRICS")
    print("="*50)
    print(f"Accuracy  : {acc*100:.2f}%")
    print(f"Precision : {prec*100:.2f}%  (of predicted fakes, how many are actually fake)")
    print(f"Recall    : {rec*100:.2f}%   (of actual fakes, how many are detected)")
    print(f"F1-Score  : {f1:.4f}     (harmonic mean of precision & recall)")
    print("="*50)

    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=['Real', 'Fake']))

    print("\nConfusion Matrix:")
    print(f"                Predicted Real  Predicted Fake")
    print(f"Actual Real     {cm[0,0]:14d}  {cm[0,1]:14d}")
    print(f"Actual Fake     {cm[1,0]:14d}  {cm[1,1]:14d}")

    # Plot
    plot_confusion_matrix(cm, save_path=args.save)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate Confusion Matrix')
    parser.add_argument('--data', type=str, default='./data_faces',
                        help='Path to dataset root (train/val/test)')
    parser.add_argument('--model', type=str, default='best_model.pth',
                        help='Path to trained model')
    parser.add_argument('--batch', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--save', type=str, default='confusion_matrix.png',
                        help='Path to save confusion matrix image')
    args = parser.parse_args()
    main(args)