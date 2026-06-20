"""
run_bonn.py
~~~~~~~~~~~
Experiment script for the Bonn EEG dataset (AB-CD-E).
Demonstrates the frequency-band virtual channel strategy (§8.4).
"""
import argparse
import os
import glob
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

from tsct.pipeline import TSCTPipeline
from tsct.sheaf import create_virtual_channels_bonn
from tsct.utils import load_bonn_txt, load_config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Path to bonn/ dataset")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)["bonn"]
    fs = cfg["sampling_rate"]

    print("Loading Bonn dataset from:", args.data_dir)
    # Sets A, B -> Healthy (0)
    # Sets C, D -> Interictal (1)
    # Set E -> Ictal (2)
    labels_map = {"set_a": 0, "set_b": 0, "set_c": 1, "set_d": 1, "set_e": 2}
    
    data = []
    labels = []
    for set_name, label in labels_map.items():
        pattern = os.path.join(args.data_dir, set_name, "*.txt")
        files = glob.glob(pattern)
        for f in files:
            sig = load_bonn_txt(f)
            # Create 5 virtual channels
            virtual_eeg = create_virtual_channels_bonn(sig, fs=fs)
            data.append(virtual_eeg)
            labels.append(label)

    if not data:
        print("No .txt files found! Check --data_dir.")
        return

    print(f"Loaded {len(data)} segments.")
    
    # Simple evaluation setup (no full cross-val in this quick script)
    # In a real run, you'd iterate through SKF folds.
    print("Test run complete. (Add CV logic here for full results)")

if __name__ == "__main__":
    main()
