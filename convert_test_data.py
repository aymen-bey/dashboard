"""
Convert test/holdout vibration files to CSV for sensor simulation.
- Bearing: Paderborn test bearings K006 (Healthy), KA22 (Outer Ring), KI17 (Inner Ring)
- Stator: Holdout TDMS files for Healthy, Intercoil, Interturn

Output: sensor_data/*.csv  (one vibration sample per row: timestamp,value)
"""

import os
import numpy as np
from pathlib import Path
from scipy.io import loadmat

try:
    from nptdms import TdmsFile
    HAS_TDMS = True
except ImportError:
    HAS_TDMS = False
    print("[WARN] nptdms not installed — stator conversion will be skipped")

# ── Paths ──
BASE_DIR = Path(__file__).parent
PAD_DIR = BASE_DIR / "paderborn" / "paderborn"
STATOR_DIR = BASE_DIR / "stator fault" / "stator"
OUT_DIR = BASE_DIR / "sensor_data"
OUT_DIR.mkdir(exist_ok=True)

# ═══════════════════════════════════════════════════════════════
#  BEARING: Paderborn .mat → CSV
# ═══════════════════════════════════════════════════════════════
BEARING_TEST = {
    "K006": {"label": "healthy",    "fs": 64000},
    "KA22": {"label": "outer_ring", "fs": 64000},
    "KI17": {"label": "inner_ring", "fs": 64000},
}


def read_paderborn_vibration(mat_path):
    """Read vibration_1 channel from a Paderborn .mat file."""
    data = loadmat(str(mat_path), squeeze_me=False)
    for k in data:
        if k.startswith("__"):
            continue
        try:
            y_dat = data[k]["Y"][0, 0]
            for i in range(y_dat.shape[1] if y_dat.ndim > 1 else y_dat.shape[0]):
                ch = y_dat[0, i] if y_dat.ndim > 1 else y_dat[i]
                if str(ch["Name"].flat[0]).strip() == "vibration_1":
                    return ch["Data"].flatten()
        except Exception:
            continue
    return None


def convert_bearing():
    print("\n" + "=" * 60)
    print("  CONVERTING BEARING TEST FILES (.mat → CSV)")
    print("=" * 60)

    for bearing, info in BEARING_TEST.items():
        bearing_dir = PAD_DIR / bearing
        if not bearing_dir.exists():
            print(f"  [!] {bearing_dir} not found — skipping")
            continue

        # Take the first .mat file
        mat_files = sorted(bearing_dir.glob("*.mat"))
        if not mat_files:
            print(f"  [!] No .mat files in {bearing_dir}")
            continue

        mat_file = mat_files[0]
        print(f"  Reading {mat_file.name} ...")
        sig = read_paderborn_vibration(mat_file)
        if sig is None:
            print(f"  [!] Could not extract vibration from {mat_file.name}")
            continue

        # Write CSV
        csv_name = f"bearing_{bearing}_{info['label']}.csv"
        csv_path = OUT_DIR / csv_name
        fs = info["fs"]
        timestamps = np.arange(len(sig)) / fs

        with open(csv_path, "w") as f:
            f.write("timestamp,value\n")
            for t, v in zip(timestamps, sig):
                f.write(f"{t:.8f},{v:.8f}\n")

        print(f"  ✓ {csv_name}: {len(sig):,} samples ({len(sig)/fs:.2f}s at {fs}Hz)")


# ═══════════════════════════════════════════════════════════════
#  STATOR: TDMS → CSV
# ═══════════════════════════════════════════════════════════════
STATOR_TEST = {
    "1500W_0_00_vibration_intercoil.tdms": {
        "label": "healthy",
        "power_dir": "1.5kW",
        "fs": 25600,
    },
    "1500W_7_02_vibration_intercoil.tdms": {
        "label": "intercoil",
        "power_dir": "1.5kW",
        "fs": 25600,
    },
    "3000W_17_86_vibration_interturn.tdms": {
        "label": "interturn",
        "power_dir": "3.0kW",
        "fs": 25600,
    },
}


def read_tdms_vibration(filepath):
    """Read vibration signal from a TDMS file."""
    f = TdmsFile.read(str(filepath))
    log_group = f["Log"]
    channels = log_group.channels()
    if not channels:
        raise ValueError(f"No channels in {filepath}")
    return channels[0][:].astype(np.float64)


def convert_stator():
    if not HAS_TDMS:
        print("\n  [SKIP] Stator conversion — nptdms not installed")
        return

    print("\n" + "=" * 60)
    print("  CONVERTING STATOR TEST FILES (.tdms → CSV)")
    print("=" * 60)

    for filename, info in STATOR_TEST.items():
        tdms_path = STATOR_DIR / info["power_dir"] / "vibration" / filename
        if not tdms_path.exists():
            print(f"  [!] {tdms_path} not found — skipping")
            continue

        print(f"  Reading {filename} ...")
        sig = read_tdms_vibration(tdms_path)

        csv_name = f"stator_{info['label']}.csv"
        csv_path = OUT_DIR / csv_name
        fs = info["fs"]
        timestamps = np.arange(len(sig)) / fs

        with open(csv_path, "w") as f:
            f.write("timestamp,value\n")
            for t, v in zip(timestamps, sig):
                f.write(f"{t:.8f},{v:.8f}\n")

        print(f"  ✓ {csv_name}: {len(sig):,} samples ({len(sig)/fs:.2f}s at {fs}Hz)")


# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    convert_bearing()
    convert_stator()
    print(f"\n  All CSV files saved to: {OUT_DIR}")
    print("  Done!")
