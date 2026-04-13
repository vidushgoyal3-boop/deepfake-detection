"""
Preprocess videos into cropped face frames.
Uses same face detection logic as inference.py (which you know works).

Input:
    data/
      real/  video1.mp4  video2.mp4 ...
      fake/  video1.mp4  video2.mp4 ...

Output:
    data_faces/
      real/  video1/  0000.jpg  0001.jpg ...
             video2/  0000.jpg  ...
      fake/  video1/  0000.jpg  ...

Usage:
    python preprocess_v2.py --data ./data --out ./data_faces
"""

import os
import cv2
import dlib
import argparse
from pathlib import Path

_detector = dlib.get_frontal_face_detector()


def extract_face(frame, size=224):
    """Detect largest face and crop."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dets = _detector(gray, 1)
    if not dets:
        return None
    d = max(dets, key=lambda r: r.width() * r.height())
    x1 = max(0, d.left());  y1 = max(0, d.top())
    x2 = min(frame.shape[1], d.right())
    y2 = min(frame.shape[0], d.bottom())
    face = frame[y1:y2, x1:x2]
    if face.size == 0:
        return None
    return cv2.resize(face, (size, size))


def process_video(video_path, output_dir, max_frames=12, num_clips=3):
    """Extract faces from 3 random clips in the video.

    Args:
        video_path: path to video file
        output_dir: folder to save cropped faces
        max_frames: max total frames to extract (default 12)
        num_clips: number of clips to sample (default 3)
    """
    import random

    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total == 0:
        cap.release()
        return 0

    # Calculate frames per clip
    frames_per_clip = max_frames // num_clips

    # Pick random starting positions for each clip
    clip_starts = sorted(random.sample(range(0, max(1, total - frames_per_clip)),
                                       min(num_clips, total // frames_per_clip)))

    saved = 0

    for start_frame in clip_starts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        for _ in range(frames_per_clip):
            ret, frame = cap.read()
            if not ret:
                break

            face = extract_face(frame)
            if face is not None:
                out_path = os.path.join(output_dir, f"{saved:04d}.jpg")
                cv2.imwrite(out_path, face, [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved += 1

    cap.release()
    return saved


def main(args):
    input_root = args.data
    output_root = args.out

    for cls in ['real', 'fake']:
        input_cls_dir = os.path.join(input_root, cls)
        output_cls_dir = os.path.join(output_root, cls)

        if not os.path.isdir(input_cls_dir):
            print(f"Skipping {cls} - folder not found: {input_cls_dir}")
            continue

        videos = sorted([f for f in os.listdir(input_cls_dir)
                        if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))])

        print(f"\n{cls.upper()}: {len(videos)} videos")

        for idx, video_file in enumerate(videos, 1):
            video_path = os.path.join(input_cls_dir, video_file)
            video_name = os.path.splitext(video_file)[0]
            output_video_dir = os.path.join(output_cls_dir, video_name)

            saved = process_video(video_path, output_video_dir, args.frames_per_video, args.num_clips)

            status = f"{saved} frames" if saved > 0 else "SKIPPED (no faces)"
            print(f"  [{idx:3d}] {video_file:40s}  {status}")

    print(f"\nOutput saved to: {output_root}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='./data',
                        help='Input folder with real/ and fake/ subfolders')
    parser.add_argument('--out', type=str, default='./data_faces',
                        help='Output folder')
    parser.add_argument('--frames_per_video', type=int, default=12,
                        help='Max frames to extract per video (default 12)')
    parser.add_argument('--num_clips', type=int, default=3,
                        help='Number of random clips per video (default 3)')
    args = parser.parse_args()

    main(args)