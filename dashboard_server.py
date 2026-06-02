"""
Motor Fault Diagnosis Dashboard Server
Replaces Node-RED: MQTT subscriber + Flask API caller + Web dashboard
"""
from flask import Flask, send_from_directory, request, jsonify
from flask_socketio import SocketIO
import paho.mqtt.client as mqtt
import requests, json, threading
import csv, io

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

PREDICT_API = "http://127.0.0.1:5000"

# Track sensors discovered on MQTT and which ones the user has added
discovered_sensors = {}   # {sensor_id: {"type": ..., "last_seen": ...}}
subscribed_sensors = set() # sensor_ids the user has added to the dashboard

def on_connect(client, userdata, flags, rc):
    print(f"[MQTT] Connected (rc={rc})")
    client.subscribe("sensors/#")

def on_message(client, userdata, msg):
    import time as _time
    parts = msg.topic.split("/")
    if len(parts) == 3 and parts[0] == "sensors" and parts[2] == "data":
        sensor_id = parts[1]
        sensor_type = "bearing" if "bearing" in sensor_id.lower() else "stator"
    else:
        return

    # Always register this sensor as discovered
    discovered_sensors[sensor_id] = {"type": sensor_type, "last_seen": _time.time()}
    socketio.emit("sensor_discovered", {"sensor": sensor_id, "type": sensor_type})

    # Only run prediction if the user has added this sensor
    if sensor_id not in subscribed_sensors:
        return

    try:
        payload = json.loads(msg.payload.decode())
        req_data = {"window": payload.get("values"), "fs": payload.get("fs")}
        endpoint = f"{PREDICT_API}/predict/{sensor_type}"
        resp = requests.post(endpoint, json=req_data, timeout=5)
        result = resp.json()
        prediction = result.get("prediction", "Unknown")
        confidence = result.get("confidence", {}).get(prediction, 0) * 100
        socketio.emit("prediction", {
            "sensor": sensor_id,
            "type": sensor_type,
            "prediction": prediction,
            "confidence": round(confidence, 1),
            "isFault": prediction != "Healthy"
        })
    except Exception as e:
        print(f"[ERROR] {sensor_id}: {e}")

def start_mqtt():
    client = mqtt.Client()
    client.on_connect = on_connect
    client.on_message = on_message
    try:
        client.connect("localhost", 1883)
        client.loop_forever()
    except Exception as e:
        print(f"[MQTT] Connection failed: {e}")

@app.route("/")
def index():
    return send_from_directory(".", "dashboard.html")

@app.route("/sensors/available")
def sensors_available():
    return jsonify([
        {"sensor": sid, "type": info["type"]}
        for sid, info in discovered_sensors.items()
    ])

@socketio.on("subscribe_sensor")
def handle_subscribe(data):
    sensor_id = data.get("sensor")
    if sensor_id:
        subscribed_sensors.add(sensor_id)
        print(f"[SUBSCRIBE] {sensor_id}")

@socketio.on("unsubscribe_sensor")
def handle_unsubscribe(data):
    sensor_id = data.get("sensor")
    if sensor_id:
        subscribed_sensors.discard(sensor_id)
        print(f"[UNSUBSCRIBE] {sensor_id}")

@app.route("/scan_file", methods=["POST"])
def scan_file():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400
        
    sensor_type = request.form.get("sensor_type", "bearing")
    fs = int(request.form.get("fs", 64000 if sensor_type == "bearing" else 25600))
    
    try:
        stream = io.StringIO(file.stream.read().decode("UTF8"), newline=None)
        csv_reader = csv.reader(stream)
        next(csv_reader, None) # Skip header
        values = []
        for row in csv_reader:
            if len(row) > 1:
                try:
                    values.append(float(row[1]))
                except ValueError:
                    pass # skip invalid rows
            if len(values) >= 1024:
                break
                
        if len(values) == 0:
            return jsonify({"error": "No valid data found in column 2"}), 400
            
        req_data = {"window": values, "fs": fs}
        endpoint = f"{PREDICT_API}/predict/{sensor_type}"
        resp = requests.post(endpoint, json=req_data, timeout=5)
        return jsonify(resp.json())
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print("=" * 50)
    print("  Motor Fault Diagnosis Dashboard")
    print("  Open http://localhost:8080 in your browser")
    print("=" * 50)
    t = threading.Thread(target=start_mqtt, daemon=True)
    t.start()
    socketio.run(app, host="0.0.0.0", port=8080, allow_unsafe_werkzeug=True)
