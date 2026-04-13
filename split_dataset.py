"""
Split dataset into train/val/test folders with 60:20:20 ratio.

Expects input folder structure:
    data_faces/
      real/
        video1/  0000.jpg  0001.jpg ...
        video2/  0000.jpg  ...
      fake/
        video1/  0000.jpg  ...

Creates output structure:
    data_split/
      train/
        real/  video1/  0000.jpg ...
        fake/  video1/  0000.jpg ...
      val/
        real/  ...
        fake/  ...
      test/
        real/  ...
        fake/  ...

Usage:
    python split_dataset.py --input ./data_faces --output ./data_split --seed 42
"""

import os
import shutil
import argparse
import random
from collections import defaultdict


def split_dataset(input_dir: str, output_dir: str, train_ratio: float = 0.6,
                  val_ratio: float = 0.2, test_ratio: float = 0.2, seed: int = 42):
    """
    Split dataset into train/val/test with given ratios.

    Args:
        input_dir: folder with real/ and fake/ subfolders
        output_dir: output folder where split structure will be created
        train_ratio: fraction for training (default 0.6 = 60%)
        val_ratio: fraction for validation (default 0.2 = 20%)
        test_ratio: fraction for testing (default 0.2 = 20%)
        seed: random seed for reproducibility
    """
    random.seed(seed)

    # Verify ratios sum to 1
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.001, \
        "Ratios must sum to 1.0"

    os.makedirs(output_dir, exist_ok=True)

    classes = ['real', 'fake']
    splits = ['train', 'val', 'test']

    # Create folder structure
    for split in splits:
        for cls in classes:
            os.makedirs(os.path.join(output_dir, split, cls), exist_ok=True)

    total_videos = 0
    split_counts = defaultdict(lambda: defaultdict(int))

    # Process each class
    for cls in classes:
        input_cls_dir = os.path.join(input_dir, cls)
        if not os.path.isdir(input_cls_dir):
            print(f"Warning: {input_cls_dir} not found, skipping {cls}")
            continue

        # Get all video folders
        videos = sorted([d for d in os.listdir(input_cls_dir)
                        if os.path.isdir(os.path.join(input_cls_dir, d))])

        print(f"\n{cls.upper()}: {len(videos)} videos")

        # Shuffle videos
        random.shuffle(videos)

        # Calculate split sizes
        n = len(videos)
        train_size = int(n * train_ratio)
        val_size = int(n * val_ratio)
        # test_size = n - train_size - val_size

        # Assign to splits
        train_videos = videos[:train_size]
        val_videos = videos[train_size:train_size + val_size]
        test_videos = videos[train_size + val_size:]

        # Copy videos to split folders
        for split, video_list in [('train', train_videos),
                                   ('val', val_videos),
                                   ('test', test_videos)]:
            for video_name in video_list:
                src = os.path.join(input_cls_dir, video_name)
                dst = os.path.join(output_dir, split, cls, video_name)
                shutil.copytree(src, dst, dirs_exist_ok=True)
                split_counts[split][cls] += 1

        total_videos += n

    # Print summary
    print("\n" + "="*60)
    print("SPLIT SUMMARY (60:20:20)")
    print("="*60)

    for split in splits:
        real_count = split_counts[split]['real']
        fake_count = split_counts[split]['fake']
        total = real_count + fake_count
        pct = 100.0 * total / total_videos if total_videos > 0 else 0

        print(f"\n{split.upper():6s}  Real: {real_count:4d}  Fake: {fake_count:4d}  "
              f"Total: {total:4d}  ({pct:5.1f}%)")

    print("\n" + "="*60)
    print(f"Total videos: {total_videos}")
    print(f"Output directory: {output_dir}")
    print("="*60 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Split dataset into train/val/test')
    parser.add_argument('--input', type=str, default='./data_faces',
                        help='Input folder with real/ and fake/ subfolders')
    parser.add_argument('--output', type=str, default='./data_split',
                        help='Output folder for split dataset')
    parser.add_argument('--train', type=float, default=0.6,
                        help='Train ratio (default 0.6 = 60%%)')
    parser.add_argument('--val', type=float, default=0.2,
                        help='Val ratio (default 0.2 = 20%%)')
    parser.add_argument('--test', type=float, default=0.2,
                        help='Test ratio (default 0.2 = 20%%)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')

    args = parser.parse_args()

    if not os.path.isdir(args.input):
        raise SystemExit(f"Input folder not found: {args.input}")

    split_dataset(args.input, args.output,
                  train_ratio=args.train,
                  val_ratio=args.val,
                  test_ratio=args.test,
                  seed=args.seed)