# Speech Emotion Recognition Model (TensorFlow + Librosa)

This project trains a deep learning Speech Emotion Recognition (SER) model using your local `datasets` folder.

## Files

- `preprocess.py` — dataset loading (including ZIP auto-extract), augmentation, feature extraction, splits, scaler/label encoder save.
- `model.py` — CNN, RNN, LSTM, and Hybrid (CNN+LSTM) architectures.
- `train.py` — end-to-end training, comparison, evaluation, and visualization.
- `predict.py` — inference utility with `predict_emotion(audio_file)`.
- `requirements.txt` — Python dependencies.

## Supported Emotions

- Happy
- Angry
- Sad
- Fearful
- Neutral
- Surprise
- Disgust

## Dataset Notes

The training pipeline automatically:
1. scans `datasets/`
2. extracts ZIP files into `datasets/extracted/`
3. recursively loads audio files (`.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`)
4. infers emotion labels from common naming conventions (RAVDESS/TESS/EMO-DB style)

## Training

Recommended Python version: **3.10 or 3.11** for best TensorFlow compatibility.
If your current environment is an alpha/dev Python build, create a stable venv before installing dependencies.

Default training compares all 4 models (`cnn`, `rnn`, `lstm`, `hybrid`) and saves the best as:

- `outputs/speech_emotion_model.h5`

Also saved:
- `outputs/artifacts/scaler.pkl`
- `outputs/artifacts/label_encoder.pkl`
- `outputs/artifacts/preprocess_config.json`
- training/evaluation plots and JSON metrics.

## Prediction

Use `predict.py` or import and call:

`predict_emotion(audio_file)`

Example output:
- Emotion: Happy
- Confidence: 94.7%

## Troubleshooting

- If class imbalance is high, try class balancing and/or reduce augmentation noise.
- If memory is constrained, use `--max_files` for pilot runs.
- If performance is low, increase duration/epochs and tune model hyperparameters.
