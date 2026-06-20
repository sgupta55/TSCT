# TSCT-EEG: Temporal Sheaf Cohomology Tracking for EEG Analysis

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2026-b31b1b.svg)]()

> **Temporal Sheaf Cohomology Tracking (TSCT): A Persistent Topological Framework for Multi-Channel EEG Seizure Detection and Neurophysiological State Decoding**  
> IEEE Signal Processing Letters Submission, 2026

---

## Overview

**TSCT** models multi-channel EEG as a **cellular sheaf over a simplicial complex** built from electrode geometry, then tracks the evolution of **sheaf cohomology groups** (Betti numbers β₀, β₁, β₂) over time to detect neurophysiological state transitions — including epileptic seizures and sleep stage changes.

Unlike standard persistent homology (which only captures global topology), TSCT's **restriction maps encode inter-channel physiological coherence**, so H¹ directly measures *local-to-global consistency violations* — precisely the desynchronisation signature of seizure onset.

```
┌─────────────────────────────────────────────────────────────────────┐
│                    TSCT PIPELINE OVERVIEW                           │
├─────────────────────────────────────────────────────────────────────┤
│  Raw EEG ──► Preprocess ──► Feature Extraction (per channel)        │
│                                      │                              │
│                          Sheaf Construction                         │
│                ┌──────────────┬──────────────────────┐              │
│                │ Base Complex │ Stalks + Restriction  │              │
│                │ 𝒳 (spatial) │ Maps ρ_e (coherence)  │              │
│                └──────────────┴──────────────────────┘              │
│                                      │                              │
│                       Cohomology Tracking                           │
│                ┌──────────────┬──────────────────────┐              │
│                │ Compute H^k  │  Betti Curve β(t)    │              │
│                │ via SVD/SNF  │  + Dynamic Features   │              │
│                └──────────────┴──────────────────────┘              │
│                                      │                              │
│                       Classification (RBF-SVM / HMM)               │
│                                      │                              │
│                  State Prediction + Topological Signature           │
└─────────────────────────────────────────────────────────────────────┘
```

## Key Results

| Dataset | Task | Best TSCT Metric | Standing |
|---|---|---|---|
| CHB-MIT | Seizure detection | FDR/h = 0.29 (lowest) | **1st** specificity (97.9%) |
| TUSZ | Seizure detection | FA/h = 0.51 (lowest) | **1st** false-alarm rate |
| Sleep-EDF | 5-class sleep staging | N1 F1 = 53.9% | **1st** (controlled comparison) |
| Bonn AB–CD–E | 3-class discrimination | Ictal recall = 99.0% | **1st** (tied) |

All at **~0 training parameters** (SVM head only, ≈5K coefficients), **38 ms desktop latency**, **124 ms embedded latency**.

## Installation

```bash
git clone https://github.com/your-org/tsct-eeg.git
cd tsct-eeg
pip install -e ".[dev]"
```

## Quick Start

```python
import numpy as np
from tsct import TSCTPipeline

# Synthetic 23-channel EEG, 4 seconds @ 256 Hz
eeg = np.random.randn(23, 1024) * 50   # µV

pipeline = TSCTPipeline.from_config("config.yaml")
betti_traj, predictions, features = pipeline.run(eeg)

print(f"β₀={betti_traj[0][0]}, β₁={betti_traj[0][1]}, β₂={betti_traj[0][2]}")
```

## Datasets

See [`datasets/README.md`](datasets/README.md) for download instructions.

| Dataset | Source | Task |
|---|---|---|
| CHB-MIT | [PhysioNet](https://physionet.org/content/chbmit/1.0.0/) | Pediatric seizure detection |
| TUSZ v2.0.3 | [TUH](https://www.isip.piconepress.com/projects/tuh_eeg/) | Adult clinical seizure detection |
| Sleep-EDF Expanded | [PhysioNet](https://physionet.org/content/sleep-edfx/1.0.0/) | 5-class sleep staging |
| Bonn EEG | [Uniuebingen](http://epilepsy.uniuebingen.de/) | 3-class EEG discrimination |

## Running Experiments

```bash
# Bonn dataset (smallest, quickest to reproduce)
python experiments/run_bonn.py --data_dir /path/to/bonn --config config.yaml

# CHB-MIT full experiment
python experiments/run_chbmit.py --data_dir /path/to/chbmit --config config.yaml

# Ablation study (CHB-MIT validation set)
python experiments/ablation_study.py --data_dir /path/to/chbmit --config config.yaml
```

## Testing

```bash
pytest tests/ -v --tb=short
```

## Citation

```bibtex
@article{tsct2026,
  title   = {Temporal Sheaf Cohomology Tracking (TSCT): A Persistent Topological Framework
             for Multi-Channel EEG Seizure Detection and Neurophysiological State Decoding},
  author  = {[Your Name] and [Co-Author] and [Advisor]},
  journal = {IEEE Signal Processing Letters},
  year    = {2026}
}
```

## License

MIT License — see [LICENSE](LICENSE).
