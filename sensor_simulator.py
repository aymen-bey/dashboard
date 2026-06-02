"""
Sensor Simulator — Reads CSV vibration data and streams to MQTT broker.
Simulates real accelerometer sensors publishing data in real-time.
"""

import argparse
import json
import time
import sys
import warnings
import numpy as np
import paho.mqtt.client as mqtt
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "sensor_data"

CSV_FILES = {
    "bearing": {
        "healthy":    "bearing_K006_healthy.csv",
        "outer_ring": "bearing_KA22_outer_ring.csv",
        "inner_ring": "bearing_KI17_inner_ring.csv",
    },
    "stator": {
        "healthy":   "stator_healthy.csv",
        "intercoil": "stator_intercoil.csv",
        "interturn": "stator_interturn.csv",
    },
}

SAMPLING_RATES = {"bearing": 64000, "stator": 25600}
BATCH_SIZE = 1024  # Send exactly 1 window at a time for Node-RED simplicity

def load_csv(sensor, condition):
    base_sensor = "bearing" if "bearing" in sensor else "stator"
    filename = CSV_FILES.get(base_sensor, {}).get(condition)
    if not filename:
        print(f"[!] Unknown sensor/condition: {sensor}/{condition}")
        return None, None
    csv_path = DATA_DIR / filename
    if not csv_path.exists():
        print(f"[!] CSV file not found: {csv_path}")
        return None, None
    print(f"  Loading {csv_path.name} ...")
    data = np.genfromtxt(str(csv_path), delimiter=",", skip_header=1)
    values = data[:, 1]
    return values, SAMPLING_RATES[base_sensor]

class SensorSimulator:
    def __init__(self, broker_host="localhost", broker_port=1883):
        import uuid
        self.broker_host = broker_host
        self.broker_port = broker_port
        client_id = f"sensor_simulator_{uuid.uuid4().hex[:8]}"
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id, protocol=mqtt.MQTTv311)
        
    def connect(self):
        print(f"\n  Connecting to MQTT broker at {self.broker_host}:{self.broker_port} ...")
        try:
            self.client.connect(self.broker_host, self.broker_port, keepalive=60)
            self.client.loop_start()
            print("  [OK] Connected to MQTT broker")
            return True
        except Exception as e:
            print(f"  [!] Failed to connect: {e}")
            return False

    def stream(self, sensor, condition, speed=100, sensor_id="1"):
        values, fs = load_csv(sensor, condition)
        if values is None:
            return

        topic = f"sensors/{sensor}/data"
        real_time_per_batch = BATCH_SIZE / fs
        sleep_time = real_time_per_batch / speed

        print(f"\n  -- Streaming {sensor}-{sensor_id}/{condition} --")
        print(f"  Topic:  {topic}")
        print(f"  Sampling 1 window every 0.5s to stabilize Dashboard")
        print(f"  Press Ctrl+C to stop\n")

        idx = 0
        batch_count = 0
        n = len(values)

        try:
            while True:
                end = idx + BATCH_SIZE
                if end > n:
                    batch = np.concatenate([values[idx:], values[: end - n]])
                else:
                    batch = values[idx:end]

                payload = {
                    "values": batch.tolist(),
                    "batch_idx": batch_count,
                    "sensor": sensor,
                    "sensor_id": sensor_id,
                    "fs": fs,
                }
                self.client.publish(topic, json.dumps(payload), qos=0)
                batch_count += 1
                
                if batch_count % 10 == 0:
                    print(f"  [>] Sent {batch_count} windows to Node-RED...")
                
                # Advance pointer by 0.5 seconds worth of data to simulate real-time sampling
                idx = (idx + int(fs * 0.5)) % n
                time.sleep(0.5)

        except KeyboardInterrupt:
            print(f"\n  Stopped after {batch_count} batches")
        finally:
            self.client.disconnect()

def main():
    parser = argparse.ArgumentParser(description="Vibration Sensor Simulator")
    parser.add_argument("--sensor", choices=["bearing1", "bearing2", "bearing3", "stator1", "stator2", "stator3", "bearing", "stator"], required=True, help="Sensor type")
    parser.add_argument("--condition", required=True, help="Fault condition (healthy, outer_ring, inner_ring, intercoil, interturn)")
    parser.add_argument("--id", default="1", help="Sensor ID (e.g. 1, 2, 3)")
    parser.add_argument("--speed", type=float, default=1.0, help="Speed multiplier (default: 1.0)")
    parser.add_argument("--broker", default="localhost", help="MQTT broker host")
    parser.add_argument("--port", type=int, default=1883, help="MQTT broker port")
    args = parser.parse_args()

    sim = SensorSimulator(args.broker, args.port)
    if sim.connect():
        sim.stream(args.sensor, args.condition, args.speed, sensor_id=args.id)

if __name__ == "__main__":
    main()
