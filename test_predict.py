from predict import predict_emotion
import sys

print("Starting prediction test...")
try:
    audio_file = "datasets/archive (1)/Actor_16/03-01-05-01-02-01-16.wav"
    emo, conf = predict_emotion(audio_file)
    print(f"Success: {emo} {conf}%")
except Exception as e:
    print(f"Error: {e}")
