"""
Training script for the Lightweight 3D CNN deepfake detector.

Usage:
    python train.py --data ./data --epochs 50 --batch 8

Expects:
    data/
      real/  *.mp4
      fake/  *.mp4

The paper trains with:
  - Adam optimizer, lr = 0.0001  (Section 4.1)
  - 4 consecutive frames per sample
  - SRM features as input (handled inside the model)
"""

import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import LightweightDeepfakeDetector
from dataset import PreprocessedDataset


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for frames, labels in loader:
            frames, labels = frames.to(device), labels.to(device)
            preds = model(frames).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    return 100.0 * correct / total if total else 0.0


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ------------------------------------------------------------------ data
    train_set = PreprocessedDataset(os.path.join(args.data, 'train'), num_frames=4, augment=True)
    val_set   = PreprocessedDataset(os.path.join(args.data, 'val'),   num_frames=4, augment=False)
    test_set  = PreprocessedDataset(os.path.join(args.data, 'test'),  num_frames=4, augment=False)

    train_loader = DataLoader(train_set, batch_size=args.batch,
                              shuffle=True,  num_workers=args.workers,
                              pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=args.batch,
                              shuffle=False, num_workers=args.workers,
                              pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=args.batch,
                              shuffle=False, num_workers=args.workers,
                              pin_memory=True)

    print(f"Train samples: {len(train_set)}  |  Val samples: {len(val_set)}  |  Test samples: {len(test_set)}")

    # ----------------------------------------------------------------- model
    model = LightweightDeepfakeDetector().to(device)
    print(f"Parameters   : {model.count_parameters():,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    start_epoch  = 1
    best_val_acc = 0.0

    # Resume from checkpoint if provided
    if args.resume and os.path.isfile(args.resume):
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch  = checkpoint['epoch'] + 1
        best_val_acc = checkpoint['val_acc']
        print(f"Resumed from '{args.resume}' — continuing from epoch {start_epoch}")
        print(f"Previous best val acc: {best_val_acc:.2f}%")

    # --------------------------------------------------------------- training
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for frames, labels in train_loader:
            frames, labels = frames.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(frames)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += labels.size(0)

        train_acc = 100.0 * correct / total
        val_acc   = evaluate(model, val_loader, device)

        print(f"Epoch [{epoch:3d}/{args.epochs}]  "
              f"Loss: {total_loss / len(train_loader):.4f}  "
              f"Train Acc: {train_acc:.2f}%  "
              f"Val Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc

    torch.save({
        'epoch':     args.epochs,
        'model':     model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'val_acc':   best_val_acc,
    }, args.save)
    test_acc = evaluate(model, test_loader, device)
    print(f"\nTraining complete. Best val acc: {best_val_acc:.2f}%")
    print(f"Test acc: {test_acc:.2f}%")
    print(f"Checkpoint saved to: {args.save}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Lightweight 3D CNN Deepfake Detector')
    parser.add_argument('--data',    type=str,   default='C:/Users/amarn/Downloads/preprocessed_2',
                        help='Path to dataset root (contains real/ and fake/)')
    parser.add_argument('--epochs',  type=int,   default=50)
    parser.add_argument('--batch',   type=int,   default=8)
    parser.add_argument('--lr',      type=float, default=1e-4,
                        help='Learning rate (paper uses 0.0001)')
    parser.add_argument('--workers', type=int,   default=4,
                        help='DataLoader worker processes')
    parser.add_argument('--save',          type=str,            default='amarv2.pth',
                        help='Path to save the best checkpoint')
    parser.add_argument('--resume',        type=str,   default=None,
                        help='Path to checkpoint to resume training from')
    args = parser.parse_args()

    if not os.path.isdir(args.data):
        raise SystemExit(f"Data folder not found: '{args.data}'")

    train(args)
