"""
One-time preprocessing script — extract and save face crops from all videos.

Run this ONCE before training. It saves cropped face images to disk so
dlib face detection does not run during every training epoch.

Usage:
    python preprocess.py --data ./data --out ./data_faces

Input layout:
    data/
      real/  video1.mp4  video2.mp4 ...
      fake/  video1.mp4  video2.mp4 ...

Output layout:
    data_faces/
      real/
        video1/  0000.jpg  0001.jpg  0002.jpg ...
        video2/  0000.jpg  ...
      fake/
        video1/  0000.jpg  ...

After preprocessing, use PreprocessedDataset in train.py instead of
DeepfakeVideoDataset — it simply loads JPEGs from disk, no dlib needed.
"""

import argparse
import os
import cv2
import dlib
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

_detector = dlib.get_frontal_face_detector()


def extract_face(bgr_frame: np.ndarray, size: int = 224) -> np.ndarray | None:
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    dets = _detector(gray, 1)
    if not dets:
        return None
    d = max(dets, key=lambda r: r.width() * r.height())
    x1 = max(0, d.left());  y1 = max(0, d.top())
    x2 = min(bgr_frame.shape[1], d.right())
    y2 = min(bgr_frame.shape[0], d.bottom())
    face = bgr_frame[y1:y2, x1:x2]
    if face.size == 0:
        return None
    return cv2.resize(face, (size, size))


def process_video(video_path: str, out_dir: str,
                  img_size: int, frames_per_video: int,
                  min_faces: int) -> tuple[str, int]:
    """
    Extract up to `frames_per_video` face crops from a single video.

    Samples frames uniformly across the video so we get diversity
    rather than just taking frames from the start.

    Returns (video_path, number_of_faces_saved).
    """
    os.makedirs(out_dir, exist_ok=True)

    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return video_path, 0

    # Sample frame indices uniformly across the video
    step    = max(1, total // frames_per_video)
    indices = list(range(0, total, step))[:frames_per_video]

    saved = 0
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        face = extract_face(frame, img_size)
        if face is not None:
            out_path = os.path.join(out_dir, f"{saved:04d}.jpg")
            cv2.imwrite(out_path, face, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1

    cap.release()

    # Remove the folder if we didn't get enough faces (bad video)
    if saved < min_faces:
        import shutil
        shutil.rmtree(out_dir, ignore_errors=True)

    return video_path, saved


def preprocess(args):
    classes = ['real', 'fake']
    tasks   = []   # (video_path, out_dir)

    for cls in classes:
        in_folder  = os.path.join(args.data, cls)
        out_folder = os.path.join(args.out,  cls)
        if not os.path.isdir(in_folder):
            print(f"[WARN] Folder not found, skipping: {in_folder}")
            continue
        for fname in sorted(os.listdir(in_folder)):
            if not fname.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                continue
            video_path = os.path.join(in_folder, fname)
            video_name = os.path.splitext(fname)[0]
            out_dir    = os.path.join(out_folder, video_name)

            # Skip videos already processed
            if os.path.isdir(out_dir) and len(os.listdir(out_dir)) >= args.min_faces:
                continue
            tasks.append((video_path, out_dir))

    total = len(tasks)
    if total == 0:
        print("Nothing to process — all videos already preprocessed.")
        return

    print(f"Videos to process : {total}")
    print(f"Frames per video  : {args.frames_per_video}")
    print(f"Output directory  : {args.out}")
    print(f"Workers           : {args.workers}")
    print()

    done = 0
    skipped = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(process_video,
                        vp, od,
                        args.img_size,
                        args.frames_per_video,
                        args.min_faces): vp
            for vp, od in tasks
        }
        for future in as_completed(futures):
            video_path, n_saved = future.result()
            done += 1
            name = os.path.basename(video_path)
            if n_saved == 0:
                skipped += 1
                status = "SKIPPED (no faces)"
            else:
                status = f"{n_saved} faces saved"
            print(f"[{done:4d}/{total}] {name:40s}  {status}")

    print(f"\nDone. {total - skipped} videos processed, {skipped} skipped.")
    print(f"Preprocessed data saved to: {args.out}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Pre-extract face crops from deepfake videos'
    )
    parser.add_argument('--data',             type=str, default='./data',
                        help='Input folder with real/ and fake/ subfolders')
    parser.add_argument('--out',              type=str, default='./data_faces',
                        help='Output folder for saved face crops')
    parser.add_argument('--img_size',         type=int, default=224,
                        help='Face crop size in pixels (default: 224)')
    parser.add_argument('--frames_per_video', type=int, default=50,
                        help='Max face frames to extract per video (default: 50)')
    parser.add_argument('--min_faces',        type=int, default=4,
                        help='Min faces required to keep a video (default: 4)')
    parser.add_argument('--workers',          type=int, default=4,
                        help='Parallel worker threads (default: 4)')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    preprocess(args)
