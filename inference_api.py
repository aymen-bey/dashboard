"""
Flask Inference API — Serves both bearing and stator fault detection models.
Accepts a window of 1024 vibration samples, extracts 14 features, runs prediction.
Node-RED Integration: Provides endpoints for batch evaluation and test data management.
"""

import numpy as np
import json
import pandas as pd
import torch
import torch.nn as nn
import scipy.signal as sp_signal
from scipy.stats import skew, kurtosis
from flask import Flask, request, jsonify
from flask_cors import CORS
from pathlib import Path

app = Flask(__name__)
CORS(app)

DEVICE = torch.device("cpu")
BASE_DIR = Path(__file__).parent

# ═══════════════════════════════════════════════════════════════
#  MODEL ARCHITECTURES
# ═══════════════════════════════════════════════════════════════

class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(),
            nn.BatchNorm1d(dim), nn.Dropout(0.3),
        )
    def forward(self, x):
        return x + self.block(x)

class UniversalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(14, 512), nn.ReLU(), nn.BatchNorm1d(512), nn.Dropout(0.3),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
        )
        self.classifier = nn.Sequential(
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 3),
        )
    def forward(self, x):
        return self.classifier(self.backbone(x))

class StatorFaultModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(14, 512), nn.ReLU(), nn.BatchNorm1d(512), nn.Dropout(0.3),
            ResidualBlock(512),
        )
        self.classifier = nn.Sequential(
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 3),
        )
    def forward(self, x):
        return self.classifier(self.backbone(x))

# ═══════════════════════════════════════════════════════════════
#  FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════

def extract_features(window, fs):
    w = np.array(window, dtype=np.float64)
    mean = np.mean(w)
    std = np.std(w) + 1e-8
    rms = np.sqrt(np.mean(w ** 2))
    peak = np.max(np.abs(w))
    skewness = skew(w)
    kurt = kurtosis(w)
    cf = peak / rms if rms > 0 else 0
    clf = peak / ((np.mean(np.sqrt(np.abs(w)))) ** 2 + 1e-8)
    sf = rms / (np.mean(np.abs(w)) + 1e-8)
    imf = peak / (np.mean(np.abs(w)) + 1e-8)

    f, psd = sp_signal.welch(w, fs, nperseg=len(w))
    se = np.sum(psd)
    sc = np.sum(f * psd) / (se + 1e-8)
    ss = np.sqrt(np.sum(((f - sc) ** 2) * psd) / (se + 1e-8))
    pf = f[np.argmax(psd)]

    return [mean, std, rms, peak, skewness, kurt, cf, clf, sf, imf, se, sc, ss, pf]

# ═══════════════════════════════════════════════════════════════
#  LOAD MODELS
# ═══════════════════════════════════════════════════════════════

BEARING_CLASSES = ["Healthy", "Outer Ring", "Inner Ring"]
STATOR_CLASSES = ["Healthy", "Intercoil", "Interturn"]

bearing_ckpt_path = BASE_DIR / "paderborn" / "model" / "best_hybrid_model.pth"
if not bearing_ckpt_path.exists():
    bearing_ckpt_path = BASE_DIR / "paderborn" / "best_hybrid_model.pth"

print(f"Loading bearing model from {bearing_ckpt_path} ...")
bearing_ckpt = torch.load(str(bearing_ckpt_path), map_location=DEVICE, weights_only=False)
bearing_model = UniversalModel().to(DEVICE)
bearing_model.load_state_dict(bearing_ckpt["model_state_dict"])
bearing_model.eval()

bearing_scaler_mean = np.array(bearing_ckpt["scalers"]["pad"]["mean"])
bearing_scaler_scale = np.array(bearing_ckpt["scalers"]["pad"]["scale"])

stator_ckpt_path = BASE_DIR / "stator fault" / "stator_fault_model.pth"
print(f"Loading stator model from {stator_ckpt_path} ...")
stator_ckpt = torch.load(str(stator_ckpt_path), map_location=DEVICE, weights_only=False)
stator_model = StatorFaultModel().to(DEVICE)
stator_model.load_state_dict(stator_ckpt["model_state_dict"])
stator_model.eval()

stator_scaler_mean = np.array(stator_ckpt["scaler"]["mean"])
stator_scaler_scale = np.array(stator_ckpt["scaler"]["scale"])

# ═══════════════════════════════════════════════════════════════
#  PREDICTION
# ═══════════════════════════════════════════════════════════════

def predict(model, scaler_mean, scaler_scale, window, fs, class_names, sensor_id=None):
    features = extract_features(window, fs)
    features = np.array(features, dtype=np.float64)
    features_scaled = (features - scaler_mean) / scaler_scale
    x = torch.FloatTensor(features_scaled).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_class = int(np.argmax(probs))

    confidence = {name: round(float(probs[i]), 4) for i, name in enumerate(class_names)}
    result = {
        "prediction": class_names[pred_class],
        "confidence": confidence
    }
    if sensor_id is not None:
        result["sensor_id"] = sensor_id
    return result

# ═══════════════════════════════════════════════════════════════
#  ENDPOINTS
# ═══════════════════════════════════════════════════════════════

from flask import send_from_directory

@app.route("/", methods=["GET"])
@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "online",
        "models_loaded": ["bearing", "stator"],
        "message": "Fault Detection Inference API is running.",
        "node_red_integration": True,
        "endpoints": {
            "bearing_prediction": "/predict/bearing (POST)",
            "stator_prediction": "/predict/stator (POST)",
            "test_data": "/api/test-data (GET)",
            "evaluation_results": "/api/evaluation-results (GET)",
            "node_red_batch": "/api/evaluate-consolidated (POST)"
        }
    })

@app.route("/images/<filename>", methods=["GET"])
def get_image(filename):
    return send_from_directory(BASE_DIR, filename)

# ═══════════════════════════════════════════════════════════════
#  NODE-RED INTEGRATION ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@app.route("/api/test-data", methods=["GET"])
def get_test_data_info():
    """Get available test data for Node-RED."""
    bearing_data = {
        "consolidated": []
    }
    stator_data = {
        "consolidated": []
    }
    
    # Check consolidated bearing data
    bearing_dir = BASE_DIR / "bearing_test_consolidated"
    if bearing_dir.exists():
        for csv in bearing_dir.glob("*.csv"):
            bearing_data["consolidated"].append(csv.name)
    
    # Check consolidated stator data
    stator_dir = BASE_DIR / "stator_test_consolidated"
    if stator_dir.exists():
        for csv in stator_dir.glob("*.csv"):
            stator_data["consolidated"].append(csv.name)
    
    return jsonify({
        "bearing_test_data": bearing_data,
        "stator_test_data": stator_data,
        "timestamp": str(np.datetime64('now'))
    })

@app.route("/api/evaluation-results", methods=["GET"])
def get_evaluation_results():
    """Get model evaluation results on consolidated test data."""
    bearing_results = None
    stator_results = None
    
    # Check for bearing evaluation results
    bearing_results_dir = BASE_DIR / "bearing_evaluation_results"
    if bearing_results_dir.exists():
        json_file = bearing_results_dir / "results.json"
        if json_file.exists():
            with open(json_file, 'r') as f:
                bearing_results = json.load(f)
    
    # Check for stator evaluation results
    stator_results_dir = BASE_DIR / "stator_evaluation_results"
    if stator_results_dir.exists():
        json_file = stator_results_dir / "results.json"
        if json_file.exists():
            with open(json_file, 'r') as f:
                stator_results = json.load(f)
    
    return jsonify({
        "bearing_evaluation": bearing_results,
        "stator_evaluation": stator_results,
        "timestamp": str(np.datetime64('now'))
    })

@app.route("/api/evaluate-consolidated", methods=["POST"])
def evaluate_consolidated():
    """Batch evaluate consolidated test data (for Node-RED workflow)."""
    try:
        data = request.get_json(force=True)
        sensor_type = data.get("sensor_type", "bearing")  # "bearing" or "stator"
        
        if sensor_type not in ["bearing", "stator"]:
            return jsonify({"error": "sensor_type must be 'bearing' or 'stator'"}), 400
        
        # Get model and classes
        if sensor_type == "bearing":
            model = bearing_model
            scaler_mean = bearing_scaler_mean
            scaler_scale = bearing_scaler_scale
            classes = BEARING_CLASSES
            fs = 48000
        else:
            model = stator_model
            scaler_mean = stator_scaler_mean
            scaler_scale = stator_scaler_scale
            classes = STATOR_CLASSES
            fs = 16000
        
        # Load test data
        import pandas as pd
        test_file = data.get("test_file")
        
        if sensor_type == "bearing":
            test_dir = BASE_DIR / "bearing_test_consolidated" / test_file
        else:
            test_dir = BASE_DIR / "stator_test_consolidated" / test_file
        
        if not test_dir.exists():
            return jsonify({"error": f"Test file not found: {test_file}"}), 404
        
        # Read and predict
        df = pd.read_csv(test_dir)
        predictions = []
        
        for idx, row in df.iterrows():
            # Extract features from row (assuming 14 feature columns)
            features = np.array(row.iloc[:14], dtype=np.float64)
            features_scaled = (features - scaler_mean) / scaler_scale
            x = torch.FloatTensor(features_scaled).unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                logits = model(x)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                pred_class = int(np.argmax(probs))
            
            confidence = {name: float(probs[i]) for i, name in enumerate(classes)}
            predictions.append({
                "sample_id": int(idx),
                "prediction": classes[pred_class],
                "confidence": confidence,
                "predicted_class_idx": pred_class
            })
        
        return jsonify({
            "sensor_type": sensor_type,
            "test_file": test_file,
            "total_samples": len(predictions),
            "predictions": predictions[:100],  # Return first 100 for brevity
            "message": "Use POST /predict/bearing or /predict/stator for real-time predictions"
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/predict/bearing", methods=["POST"])
def predict_bearing():
    try:
        data = request.get_json(force=True)
    except Exception as e:
        print("Failed to parse JSON:", e)
        return jsonify({"error": "Invalid JSON"}), 400

    if not data or "window" not in data:
        print("Bad Request data:", data)
        return jsonify({"error": "Missing 'window'"}), 400
        
    window = data["window"]
    fs = data.get("fs", 48000)
    sensor_id = data.get("sensor_id")
    result = predict(bearing_model, bearing_scaler_mean, bearing_scaler_scale, window, fs, BEARING_CLASSES, sensor_id)
    return jsonify(result)

@app.route("/predict/stator", methods=["POST"])
def predict_stator():
    try:
        data = request.get_json(force=True)
    except Exception as e:
        print("Failed to parse JSON:", e)
        return jsonify({"error": "Invalid JSON"}), 400

    if not data or "window" not in data:
        print("Bad Request data:", data)
        return jsonify({"error": "Missing 'window'"}), 400
        
    window = data["window"]
    fs = data.get("fs", 16000)
    sensor_id = data.get("sensor_id")
    result = predict(stator_model, stator_scaler_mean, stator_scaler_scale, window, fs, STATOR_CLASSES, sensor_id)
    return jsonify(result)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
