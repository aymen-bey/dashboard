import subprocess
import time
import sys

# Define the 6 sensor commands with varied conditions
commands = [
    ["python", "sensor_simulator.py", "--sensor", "bearing1", "--condition", "healthy"],
    ["python", "sensor_simulator.py", "--sensor", "bearing2", "--condition", "outer_ring"],
    ["python", "sensor_simulator.py", "--sensor", "bearing3", "--condition", "inner_ring"],
    ["python", "sensor_simulator.py", "--sensor", "stator1", "--condition", "healthy"],
    ["python", "sensor_simulator.py", "--sensor", "stator2", "--condition", "intercoil"],
    ["python", "sensor_simulator.py", "--sensor", "stator3", "--condition", "interturn"]
]

processes = []

print("🚀 Starting all 6 sensor simulators...")

try:
    # Launch all processes in the background
    for cmd in commands:
        print(f"Starting: {' '.join(cmd)}")
        p = subprocess.Popen(cmd)
        processes.append(p)
        time.sleep(0.5) # Small stagger to avoid overwhelming the system
        
    print("\n✅ All sensors are streaming data to MQTT!")
    print("👉 View your dashboard at http://localhost:1880/ui")
    print("\nPress Ctrl+C at any time to stop all sensors.\n")
    
    # Keep the main script alive to listen for Ctrl+C
    while True:
        time.sleep(1)
        
except KeyboardInterrupt:
    print("\n🛑 Stopping all sensors...")
    for p in processes:
        p.terminate()
    print("✅ All processes stopped. Goodbye!")
    sys.exit(0)
