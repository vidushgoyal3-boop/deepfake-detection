"""
Dataset loader for deepfake detection.

Expects this directory layout:
    data/
      real/   video1.mp4  video2.mp4 ...
      fake/   video1.mp4  video2.mp4 ...

For each sample the loader:
  1. Opens a random video from real/ or fake/
  2. Seeks to a random start position
  3. Reads NUM_FRAMES consecutive frames
  4. Detects and crops the face in each frame using dlib
  5. Returns a stacked tensor [T, 3, H, W] + integer label (0=real, 1=fake)

Install dependencies:
    pip install torch torchvision opencv-python dlib
"""

import os
import random

import cv2
import numpy as np
import dlib
import torch
from torch.utils.data import Dataset
from torchvision import transforms


# Dlib face detector — loaded once at module level (heavy to initialise)
_detector = dlib.get_frontal_face_detector()


def extract_face(bgr_frame: np.ndarray, size: int = 224) -> np.ndarray | None:
    """
    Detect the largest face in a BGR frame, crop and resize it.
    Returns None if no face is detected.
    """
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    dets = _detector(gray, 1)
    if not dets:
        return None
    # Use the largest detection
    d = max(dets, key=lambda r: r.width() * r.height())
    x1, y1 = max(0, d.left()),  max(0, d.top())
    x2, y2 = min(bgr_frame.shape[1], d.right()), min(bgr_frame.shape[0], d.bottom())
    face = bgr_frame[y1:y2, x1:x2]
    if face.size == 0:
        return None
    return cv2.resize(face, (size, size))


class DeepfakeVideoDataset(Dataset):
    """
    Loads T consecutive face frames from deepfake / real video files.

    Args:
        root         : path to data folder (must contain real/ and fake/ subfolders)
        num_frames   : consecutive frames per sample — paper uses 4
        img_size     : spatial size of each cropped face in pixels
        augment      : apply random horizontal flip (use True for training only)
        max_attempts : how many random start positions to try before giving up
    """

    LABEL = {'real': 0, 'fake': 1}

    def __init__(self,
                 root: str,
                 num_frames: int = 4,
                 img_size: int = 224,
                 augment: bool = False,
                 max_attempts: int = 10):
        self.num_frames   = num_frames
        self.img_size     = img_size
        self.max_attempts = max_attempts

        aug_transforms = [transforms.RandomHorizontalFlip()] if augment else []
        self.transform = transforms.Compose([
            transforms.ToTensor(),                    # uint8 [0,255] -> float [0,1]
            transforms.Normalize([0.5, 0.5, 0.5],
                                 [0.5, 0.5, 0.5]),   # -> [-1, 1]
            *aug_transforms,
        ])

        # Collect (video_path, label) pairs
        self.samples: list[tuple[str, int]] = []
        for cls, lbl in self.LABEL.items():
            folder = os.path.join(root, cls)
            if not os.path.isdir(folder):
                raise FileNotFoundError(
                    f"Expected subfolder '{cls}' inside '{root}'"
                )
            for fname in sorted(os.listdir(folder)):
                if fname.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    self.samples.append((os.path.join(folder, fname), lbl))

        if not self.samples:
            raise RuntimeError(f"No video files found under '{root}'")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]

        faces = []
        for _ in range(self.max_attempts):
            faces = self._load_clip(path)
            if len(faces) >= self.num_frames:
                break

        # Pad with last valid face (or blank) if still short
        blank = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        while len(faces) < self.num_frames:
            faces.append(faces[-1] if faces else blank)

        # BGR -> RGB, apply transforms, stack into [T, 3, H, W]
        tensors = [self.transform(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                   for f in faces[:self.num_frames]]
        frames = torch.stack(tensors, dim=0)   # [T, 3, H, W]
        return frames, label

    def _load_clip(self, video_path: str) -> list[np.ndarray]:
        """
        Open a video, seek to a random position, read consecutive frames,
        detect faces, and return a list of cropped face images.
        """
        cap   = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start = random.randint(0, max(0, total - self.num_frames * 2))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

        faces: list[np.ndarray] = []
        while len(faces) < self.num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            face = extract_face(frame, self.img_size)
            if face is not None:
                faces.append(face)

        cap.release()
        return faces


class PreprocessedDataset(Dataset):
    """
    Fast dataset that loads pre-extracted face JPEGs from disk.
    Use this after running preprocess.py — no dlib, no video decoding.

    Expects:
        data_faces/
          real/  video1/  0000.jpg  0001.jpg ...
          fake/  video1/  0000.jpg  ...

    For each sample it picks a random video folder and loads
    num_frames consecutive (or randomly sampled) JPEGs from it.
    """

    LABEL = {'real': 0, 'fake': 1}

    def __init__(self,
                 root: str,
                 num_frames: int = 4,
                 augment: bool = False):
        self.num_frames = num_frames

        aug_transforms = [transforms.RandomHorizontalFlip()] if augment else []
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5],
                                 [0.5, 0.5, 0.5]),
            *aug_transforms,
        ])

        # Each sample = (list_of_jpeg_paths, label)
        self.samples: list[tuple[list[str], int]] = []
        for cls, lbl in self.LABEL.items():
            cls_dir = os.path.join(root, cls)
            if not os.path.isdir(cls_dir):
                raise FileNotFoundError(f"Expected folder: {cls_dir}")
            for video_name in sorted(os.listdir(cls_dir)):
                video_dir = os.path.join(cls_dir, video_name)
                if not os.path.isdir(video_dir):
                    continue
                jpegs = sorted([
                    os.path.join(video_dir, f)
                    for f in os.listdir(video_dir)
                    if f.lower().endswith('.jpg')
                ])
                if len(jpegs) >= num_frames:
                    self.samples.append((jpegs, lbl))

        if not self.samples:
            raise RuntimeError(f"No preprocessed clips found under '{root}'")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        jpegs, label = self.samples[idx]

        # Pick a random consecutive window of num_frames images
        start = random.randint(0, len(jpegs) - self.num_frames)
        paths = jpegs[start: start + self.num_frames]

        tensors = []
        for p in paths:
            img = cv2.imread(p)                            # BGR
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)    # RGB
            img = cv2.resize(img, (224, 224))

            tensors.append(self.transform(img))

        return torch.stack(tensors, dim=0), label          # [T, 3, H, W]
