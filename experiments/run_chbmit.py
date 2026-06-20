"""
run_chbmit.py
~~~~~~~~~~~~~
Experiment script for CHB-MIT Scalp EEG database.
"""
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    
    print("CHB-MIT experiment script (placeholder).")
    print(f"Data dir: {args.data_dir}")

if __name__ == "__main__":
    main()
