"""Inference utility for Speech Emotion Recognition model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
from tensorflow.keras.models import load_model

from preprocess import PreprocessConfig, extract_features_from_file, load_saved_artifacts, transform_with_scaler


def _build_config_from_dict(payload: dict) -> PreprocessConfig:
    return PreprocessConfig(
        sample_rate=int(payload.get("sample_rate", 22050)),
        duration=float(payload.get("duration", 3.0)),
        n_mfcc=int(payload.get("n_mfcc", 40)),
        include_chroma=bool(payload.get("include_chroma", True)),
        include_mel=bool(payload.get("include_mel", True)),
        include_zcr=bool(payload.get("include_zcr", True)),
        include_rms=bool(payload.get("include_rms", True)),
        n_fft=int(payload.get("n_fft", 2048)),
        hop_length=int(payload.get("hop_length", 512)),
        max_frames=int(payload.get("max_frames", 130)),
        random_state=int(payload.get("random_state", 42)),
    )


_cached_model = None
_cached_scaler = None
_cached_le = None
_cached_cfg = None

def get_cached_artifacts(model_path, artifacts_dir):
    global _cached_model, _cached_scaler, _cached_le, _cached_cfg
    if _cached_model is None:
        _cached_model = load_model(model_path)
        _cached_scaler, _cached_le, config_payload = load_saved_artifacts(artifacts_dir)
        _cached_cfg = _build_config_from_dict(config_payload)
    return _cached_model, _cached_scaler, _cached_le, _cached_cfg

def predict_emotion(
    audio_file: str,
    model_path: str = "outputs/speech_emotion_model.h5",
    artifacts_dir: str = "outputs/artifacts",
) -> Tuple[str, float]:
    """Predict emotion from an audio file.

    Args:
        audio_file: Path to .wav/.mp3 file.
        model_path: Path to trained Keras model.
        artifacts_dir: Directory containing scaler, label encoder, and preprocess config.

    Returns:
        (predicted_emotion, confidence_percent)
    """
    audio_path = Path(audio_file)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_file}")

    model, scaler, label_encoder, cfg = get_cached_artifacts(model_path, artifacts_dir)

    features = extract_features_from_file(audio_path, cfg)
    batch = np.expand_dims(features, axis=0)
    batch = transform_with_scaler(batch, scaler)

    probs = model.predict(batch, verbose=0)[0]
    pred_idx = int(np.argmax(probs))

    emotion = label_encoder.inverse_transform([pred_idx])[0]
    confidence = float(probs[pred_idx] * 100.0)

    return emotion, confidence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict emotion from a speech audio file")
    parser.add_argument("audio_file", type=str, help="Input .wav/.mp3 file")
    parser.add_argument("--model_path", type=str, default="outputs/speech_emotion_model.h5")
    parser.add_argument("--artifacts_dir", type=str, default="outputs/artifacts")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    emotion, confidence = predict_emotion(
        audio_file=args.audio_file,
        model_path=args.model_path,
        artifacts_dir=args.artifacts_dir,
    )

    print(f"Emotion: {emotion.capitalize()}")
    print(f"Confidence: {confidence:.1f}%")


if __name__ == "__main__":
    main()
