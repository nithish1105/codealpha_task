"""Data loading, augmentation, feature extraction, and preprocessing utilities.

This module prepares speech emotion recognition datasets from folders or ZIP files,
extracts MFCC-based features (plus optional acoustic features), performs
normalization/encoding, and returns train/validation/test splits.
"""

from __future__ import annotations

import json
import os
import pickle
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.utils import to_categorical

# Canonical target emotions requested by the project
TARGET_EMOTIONS = [
    "happy",
    "angry",
    "sad",
    "fearful",
    "neutral",
    "surprise",
    "disgust",
]

# RAVDESS emotion id mapping (03-01-XX-... naming)
# calm (02) is mapped to neutral to stay within requested class set.
RAVDESS_EMOTION_MAP = {
    "01": "neutral",
    "02": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprise",
}

# EMO-DB letter mapping (common shorthand in filenames)
# boredom (L) is mapped to neutral in this 7-class setup.
EMODB_EMOTION_MAP = {
    "W": "angry",
    "L": "neutral",
    "E": "disgust",
    "A": "fearful",
    "F": "happy",
    "T": "sad",
    "N": "neutral",
}

WORD_EMOTION_MAP = {
    "happy": "happy",
    "happiness": "happy",
    "angry": "angry",
    "anger": "angry",
    "sad": "sad",
    "fear": "fearful",
    "fearful": "fearful",
    "neutral": "neutral",
    "surprise": "surprise",
    "surprised": "surprise",
    "disgust": "disgust",
    "disgusted": "disgust",
    "bored": "neutral",
    "calm": "neutral",
}

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


@dataclass
class PreprocessConfig:
    """Configuration for preprocessing and feature extraction."""

    sample_rate: int = 22050
    duration: float = 3.0
    n_mfcc: int = 40
    include_chroma: bool = True
    include_mel: bool = True
    include_zcr: bool = True
    include_rms: bool = True
    n_fft: int = 2048
    hop_length: int = 512
    max_frames: int = 130
    random_state: int = 42


# -----------------------------
# Dataset handling
# -----------------------------
def ensure_zip_datasets_extracted(dataset_dir: Path) -> List[Path]:
    """Extract all ZIP files in dataset_dir to `dataset_dir/extracted`.

    Returns:
        List of extraction directories.
    """
    extracted_root = dataset_dir / "extracted"
    extracted_root.mkdir(parents=True, exist_ok=True)

    extracted_dirs: List[Path] = []
    zip_files = sorted(dataset_dir.glob("*.zip"))

    for zip_path in zip_files:
        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", zip_path.stem)
        out_dir = extracted_root / safe_name

        # Skip re-extraction if output folder already exists and is populated.
        if out_dir.exists() and any(out_dir.rglob("*")):
            extracted_dirs.append(out_dir)
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)
        extracted_dirs.append(out_dir)

    return extracted_dirs


def infer_emotion_from_path(file_path: Path) -> Optional[str]:
    """Infer emotion label from filename or folder patterns.

    Supports:
      - RAVDESS numeric naming (03-01-XX-...)
      - TESS / folder-name keywords
      - EMO-DB shorthand letter patterns
    """
    name = file_path.name
    stem_lower = file_path.stem.lower()
    whole_path_lower = str(file_path).lower()

    # 1) RAVDESS style filename pattern
    ravdess_match = re.match(r"^\d{2}-\d{2}-(\d{2})-\d{2}-\d{2}-\d{2}-\d{2}$", file_path.stem)
    if ravdess_match:
        code = ravdess_match.group(1)
        emotion = RAVDESS_EMOTION_MAP.get(code)
        if emotion in TARGET_EMOTIONS:
            return emotion

    # 2) Keyword-based inference (TESS and generic datasets)
    for token, mapped in WORD_EMOTION_MAP.items():
        if token in stem_lower or token in whole_path_lower:
            return mapped

    # 3) EMO-DB shorthand letters (e.g., 03a01Fa.wav where F means happiness)
    # Search near end of filename to reduce accidental matches.
    emodb_match = re.search(r"([WLEAFTN])(?=[a-z]?$)", file_path.stem, flags=re.IGNORECASE)
    if emodb_match:
        letter = emodb_match.group(1).upper()
        emotion = EMODB_EMOTION_MAP.get(letter)
        if emotion in TARGET_EMOTIONS:
            return emotion

    # 4) As a fallback, scan all tokens split by non-alphabetic separators.
    tokens = re.split(r"[^a-zA-Z]+", stem_lower)
    for token in tokens:
        mapped = WORD_EMOTION_MAP.get(token)
        if mapped:
            return mapped

    return None


def collect_audio_files(dataset_dir: Path) -> List[Path]:
    """Collect all valid audio files from dataset_dir recursively."""
    files: List[Path] = []
    for path in dataset_dir.rglob("*"):
        if not path.is_file():
            continue
        if "__macosx" in str(path).lower():
            continue
        if path.suffix.lower() in AUDIO_EXTENSIONS:
            files.append(path)
    return sorted(files)


# -----------------------------
# Audio and feature processing
# -----------------------------
def load_and_standardize_audio(audio_path: Path, cfg: PreprocessConfig) -> np.ndarray:
    """Load, trim silence, normalize amplitude, and fix waveform duration."""
    waveform, _ = librosa.load(audio_path, sr=cfg.sample_rate)

    # Trim low-energy leading/trailing silence
    waveform, _ = librosa.effects.trim(waveform, top_db=30)

    target_len = int(cfg.sample_rate * cfg.duration)
    if len(waveform) > target_len:
        waveform = waveform[:target_len]
    elif len(waveform) < target_len:
        waveform = np.pad(waveform, (0, target_len - len(waveform)), mode="constant")

    peak = np.max(np.abs(waveform)) + 1e-8
    waveform = waveform / peak

    return waveform.astype(np.float32)


def _fit_length(waveform: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    target_len = int(cfg.sample_rate * cfg.duration)
    if len(waveform) > target_len:
        waveform = waveform[:target_len]
    elif len(waveform) < target_len:
        waveform = np.pad(waveform, (0, target_len - len(waveform)), mode="constant")

    peak = np.max(np.abs(waveform)) + 1e-8
    waveform = waveform / peak
    return waveform.astype(np.float32)


def augment_waveform(waveform: np.ndarray, cfg: PreprocessConfig) -> List[np.ndarray]:
    """Apply project-required augmentations.

    Includes:
      1) Add noise
      2) Pitch shift
      3) Time stretch
      4) Speed change
    """
    augmented: List[np.ndarray] = []

    # Additive Gaussian noise
    noise = np.random.randn(len(waveform)).astype(np.float32)
    noisy = waveform + 0.003 * noise
    augmented.append(_fit_length(noisy, cfg))

    # Pitch shifting
    n_steps = float(np.random.uniform(-2.0, 2.0))
    pitched = librosa.effects.pitch_shift(waveform, sr=cfg.sample_rate, n_steps=n_steps)
    augmented.append(_fit_length(pitched, cfg))

    # Time stretching
    stretch_rate = float(np.random.uniform(0.8, 1.2))
    stretched = librosa.effects.time_stretch(waveform, rate=stretch_rate)
    augmented.append(_fit_length(stretched, cfg))

    # Speed change via index resampling
    speed_factor = float(np.random.uniform(0.9, 1.1))
    indices = np.round(np.arange(0, len(waveform), speed_factor)).astype(int)
    indices = indices[indices < len(waveform)]
    speed_changed = waveform[indices]
    augmented.append(_fit_length(speed_changed, cfg))

    return augmented


def _standardize_feature_block(block: np.ndarray) -> np.ndarray:
    """Standardize each feature block independently for numerical stability."""
    mean = np.mean(block, axis=1, keepdims=True)
    std = np.std(block, axis=1, keepdims=True) + 1e-8
    return (block - mean) / std


def extract_feature_tensor(waveform: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Extract feature tensor with MFCC + optional features.

    Output shape: (timesteps, feature_dim)
    """
    blocks: List[np.ndarray] = []

    # MFCC (main required feature)
    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=cfg.sample_rate,
        n_mfcc=cfg.n_mfcc,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
    )
    blocks.append(_standardize_feature_block(mfcc))

    if cfg.include_chroma:
        chroma = librosa.feature.chroma_stft(
            y=waveform,
            sr=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
        )
        blocks.append(_standardize_feature_block(chroma))

    if cfg.include_mel:
        mel = librosa.feature.melspectrogram(
            y=waveform,
            sr=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            n_mels=64,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        blocks.append(_standardize_feature_block(mel_db))

    if cfg.include_zcr:
        zcr = librosa.feature.zero_crossing_rate(waveform, hop_length=cfg.hop_length)
        blocks.append(_standardize_feature_block(zcr))

    if cfg.include_rms:
        rms = librosa.feature.rms(y=waveform, hop_length=cfg.hop_length)
        blocks.append(_standardize_feature_block(rms))

    feature_matrix = np.vstack(blocks)

    # Fix time dimension for batching across samples.
    feature_matrix = librosa.util.fix_length(feature_matrix, size=cfg.max_frames, axis=1)

    # Convert to (timesteps, feature_dim)
    return feature_matrix.T.astype(np.float32)


def extract_features_from_file(audio_path: Path, cfg: PreprocessConfig) -> np.ndarray:
    waveform = load_and_standardize_audio(audio_path, cfg)
    return extract_feature_tensor(waveform, cfg)


# -----------------------------
# Scaling and split helpers
# -----------------------------
def fit_scaler_on_train(X_train: np.ndarray) -> StandardScaler:
    """Fit scaler on train split by flattening temporal axis."""
    scaler = StandardScaler()
    reshaped = X_train.reshape(-1, X_train.shape[-1])
    scaler.fit(reshaped)
    return scaler


def transform_with_scaler(X: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    reshaped = X.reshape(-1, X.shape[-1])
    transformed = scaler.transform(reshaped)
    return transformed.reshape(X.shape).astype(np.float32)


def train_val_test_split(
    X: np.ndarray,
    y_idx: np.ndarray,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into 70% train, 15% val, 15% test with stratification."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y_idx,
        test_size=0.30,
        random_state=random_state,
        stratify=y_idx,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=random_state,
        stratify=y_temp,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


# -----------------------------
# End-to-end preparation
# -----------------------------
def prepare_datasets(
    dataset_dir: str,
    output_dir: str,
    cfg: Optional[PreprocessConfig] = None,
    use_augmentation: bool = True,
    max_files: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Prepare dataset tensors, labels, and preprocessing artifacts.

    Artifacts saved under `<output_dir>/artifacts`:
      - scaler.pkl
      - label_encoder.pkl
      - preprocess_config.json
      - dataset_splits.npz
    """
    cfg = cfg or PreprocessConfig()

    dataset_path = Path(dataset_dir)
    output_path = Path(output_dir)
    artifacts_dir = output_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Extract any ZIPs into datasets/extracted/*
    ensure_zip_datasets_extracted(dataset_path)

    # Collect files from the full dataset directory (includes extracted content)
    audio_files = collect_audio_files(dataset_path)
    if max_files is not None:
        audio_files = audio_files[: max(1, max_files)]

    X_list: List[np.ndarray] = []
    y_labels: List[str] = []

    for audio_file in audio_files:
        emotion = infer_emotion_from_path(audio_file)
        if emotion not in TARGET_EMOTIONS:
            continue

        try:
            waveform = load_and_standardize_audio(audio_file, cfg)
            base_features = extract_feature_tensor(waveform, cfg)
            X_list.append(base_features)
            y_labels.append(emotion)

            if use_augmentation:
                for augmented_waveform in augment_waveform(waveform, cfg):
                    aug_features = extract_feature_tensor(augmented_waveform, cfg)
                    X_list.append(aug_features)
                    y_labels.append(emotion)

        except Exception as exc:  # pragma: no cover - defensive file-level guard
            print(f"[WARN] Skipping file due to processing error: {audio_file}\n       {exc}")

    if not X_list:
        raise RuntimeError(
            "No usable audio samples were found. "
            "Check dataset folder and filename emotion patterns."
        )

    X = np.stack(X_list).astype(np.float32)
    y_raw = np.array(y_labels)

    label_encoder = LabelEncoder()
    y_idx = label_encoder.fit_transform(y_raw)

    X_train, X_val, X_test, y_train_idx, y_val_idx, y_test_idx = train_val_test_split(
        X,
        y_idx,
        random_state=cfg.random_state,
    )

    scaler = fit_scaler_on_train(X_train)
    X_train = transform_with_scaler(X_train, scaler)
    X_val = transform_with_scaler(X_val, scaler)
    X_test = transform_with_scaler(X_test, scaler)

    num_classes = len(label_encoder.classes_)
    y_train = to_categorical(y_train_idx, num_classes=num_classes)
    y_val = to_categorical(y_val_idx, num_classes=num_classes)
    y_test = to_categorical(y_test_idx, num_classes=num_classes)

    # Save artifacts
    with open(artifacts_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    with open(artifacts_dir / "label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)

    config_payload = asdict(cfg)
    config_payload.update(
        {
            "num_classes": int(num_classes),
            "class_names": label_encoder.classes_.tolist(),
            "timesteps": int(X_train.shape[1]),
            "feature_dim": int(X_train.shape[2]),
        }
    )

    with open(artifacts_dir / "preprocess_config.json", "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)

    np.savez_compressed(
        artifacts_dir / "dataset_splits.npz",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )

    print("[INFO] Dataset preparation complete")
    print(f"       Total samples: {len(X)}")
    print(f"       Classes: {label_encoder.classes_.tolist()}")
    print(f"       Train/Val/Test: {len(X_train)}/{len(X_val)}/{len(X_test)}")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "y_train_idx": y_train_idx,
        "y_val_idx": y_val_idx,
        "y_test_idx": y_test_idx,
        "label_encoder": label_encoder,
        "scaler": scaler,
        "config": config_payload,
    }


def load_saved_artifacts(artifacts_dir: str) -> Tuple[StandardScaler, LabelEncoder, Dict]:
    """Load scaler, label encoder, and preprocess config from disk."""
    artifacts = Path(artifacts_dir)

    with open(artifacts / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open(artifacts / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    with open(artifacts / "preprocess_config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    return scaler, label_encoder, config
