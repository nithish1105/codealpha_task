from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import tempfile
import sys
from pathlib import Path

# Add the current directory so predict.py can be imported
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from predict import predict_emotion

app = Flask(__name__, static_url_path='', static_folder='.')
CORS(app)

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file part in request'}), 400
    
    file = request.files['audio']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if not os.path.exists('outputs/speech_emotion_model.h5'):
        return jsonify({
            'error': 'Model not trained yet! Please run: python train.py --max_files 200 (or place datasets in datasets/ dir)'
        }), 500

    temp_dir = tempfile.mkdtemp()
    temp_path = os.path.join(temp_dir, file.filename)
    file.save(temp_path)

    try:
        emotion, confidence = predict_emotion(
            audio_file=temp_path,
            model_path='outputs/speech_emotion_model.h5',
            artifacts_dir='outputs/artifacts'
        )
        return jsonify({
            'emotion': emotion,
            'confidence': confidence
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == '__main__':
    print("Pre-loading model and JIT functions to prevent deadlocks...")
    try:
        from predict import get_cached_artifacts
        import numpy as np
        get_cached_artifacts('outputs/speech_emotion_model.h5', 'outputs/artifacts')
    except Exception as e:
        print("Warmup skipped:", e)
        
    print("Starting Speech Emotion Recognition Server...")
    print("Go to http://127.0.0.1:5001 in your browser.")
    app.run(debug=False, port=5001, threaded=False)
