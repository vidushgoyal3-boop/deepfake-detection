"""
Reorganizes flat folders of face images into per-video subfolders.

Before:
    data_faces/train/real/  id0_id1_0000_frame0_face1.jpg
                            id0_id1_0000_frame60_face2.jpg
                            id0_id1_0001_frame0_face1.jpg

After:
    data_faces/train/real/  id0_id1_0000/  0000.jpg  0001.jpg ...
                            id0_id1_0001/  0000.jpg  ...

Usage:
    python reorganize.py --data ./data_faces
"""

import os
import argparse
import shutil


def reorganize(folder: str):
    """Group flat images in folder into subfolders by video name."""

    images = [f for f in os.listdir(folder)
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if not images:
        print(f"  No images found in {folder}")
        return

    # Group by video name — everything before '_frame'
    groups: dict[str, list[str]] = {}
    for fname in images:
        if '_frame' in fname:
            video_name = fname.split('_frame')[0]
        else:
            # fallback — use first 3 underscore parts
            parts = fname.split('_')
            video_name = '_'.join(parts[:3])

        if video_name not in groups:
            groups[video_name] = []
        groups[video_name].append(fname)

    print(f"  Found {len(images)} images → {len(groups)} videos")

    # Move each image into its video subfolder
    for video_name, files in groups.items():
        video_dir = os.path.join(folder, video_name)
        os.makedirs(video_dir, exist_ok=True)

        for i, fname in enumerate(sorted(files)):
            src = os.path.join(folder, fname)
            dst = os.path.join(video_dir, f"{i:04d}.jpg")
            shutil.move(src, dst)

    print(f"  Done reorganizing {folder}")


def main(args):
    splits = ['train', 'val', 'test']
    classes = ['real', 'fake']

    for split in splits:
        for cls in classes:
            folder = os.path.join(args.data, split, cls)
            if os.path.isdir(folder):
                print(f"Processing {split}/{cls}...")
                reorganize(folder)
            else:
                print(f"Skipping {folder} (not found)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='./data_faces',
                        help='Root folder containing train/val/test subfolders')
    args = parser.parse_args()
    main(args)
