"""
Inference script — test a single video for deepfake detection.

Usage:
    python inference.py --video myvideo.mp4 --model best_model.pth

Output:
    Result: FAKE  (confidence: 94.3%)
"""

import argparse
import os
import cv2
import dlib
import numpy as np
import torch
from model import LightweightDeepfakeDetector
from torchvision import transforms

_detector = dlib.get_frontal_face_detector()

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5],
                         [0.5, 0.5, 0.5]),
])


def extract_face(frame: np.ndarray, size: int = 224) -> np.ndarray | None:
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


def predict(video_path: str, model, device, num_frames: int = 4,
            num_clips: int = 10, save_frames_dir: str = None) -> tuple[str, float]:
    """
    Sample multiple clips of 4 frames from the video,
    average predictions across all clips for a robust result.
    """
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total == 0:
        cap.release()
        raise ValueError(f"Could not read video: {video_path}")

    # Sample start positions spread across the video
    step   = max(1, total // num_clips)
    starts = [i * step for i in range(num_clips)]

    all_probs = []

    # Create output directory if saving frames
    if save_frames_dir:
        os.makedirs(save_frames_dir, exist_ok=True)

    for clip_idx, start in enumerate(starts):
        faces = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

        while len(faces) < num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            face = extract_face(frame)
            if face is not None:
                faces.append(face)

        if len(faces) < num_frames:
            continue

        # Save cropped faces if requested
        if save_frames_dir:
            clip_dir = os.path.join(save_frames_dir, f"clip_{clip_idx:02d}")
            os.makedirs(clip_dir, exist_ok=True)
            for i, face in enumerate(faces[:num_frames]):
                cv2.imwrite(os.path.join(clip_dir, f"{i:04d}.jpg"), face)

        # Build tensor [1, T, 3, H, W]
        tensors = [TRANSFORM(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                   for f in faces[:num_frames]]
        clip = torch.stack(tensors, dim=0).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(clip)
            probs  = torch.softmax(logits, dim=1)
            all_probs.append(probs.cpu())

    cap.release()

    if not all_probs:
        raise ValueError("No faces detected in video.")

    # Average probabilities across all clips
    avg_probs  = torch.stack(all_probs).mean(dim=0)  # [1, 2]
    pred_class = avg_probs.argmax(dim=1).item()       # 0=real, 1=fake
    confidence = avg_probs[0][pred_class].item() * 100

    label = "FAKE" if pred_class == 1 else "REAL"
    return label, confidence


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    model = LightweightDeepfakeDetector().to(device)
    checkpoint = torch.load(args.model, map_location=device)

    # Handle both plain state_dict and checkpoint dict
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    print(f"Model loaded from: {args.model}")
    print(f"Analyzing video : {args.video}")
    print()

    label, confidence = predict(args.video, model, device, save_frames_dir=args.save_frames)

    print(f"Result     : {label}")
    print(f"Confidence : {confidence:.1f}%")

    if args.save_frames:
        print(f"Frames saved to: {args.save_frames}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Deepfake Detection Inference')
    parser.add_argument('--video', type=str, required=True,
                        help='Path to input video file')
    parser.add_argument('--model', type=str, default='best_model.pth',
                        help='Path to trained model checkpoint')
    parser.add_argument('--save_frames', type=str, default='output_f',
                        help='Directory to save extracted cropped faces (optional)')
    args = parser.parse_args()
    main(args)
