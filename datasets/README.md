# TSCT EEG Datasets

This directory is intended to store the downloaded EEG datasets.

## Bonn EEG Database

Smallest dataset (3-class discrimination). Good for quick verification.

```bash
cd datasets
./download_bonn.sh
```

## CHB-MIT Scalp EEG Database

Pediatric seizure detection dataset from PhysioNet. Required for reproducing the main results.

```bash
cd datasets
./download_chbmit.sh
```

## Sleep-EDF Expanded

Used for the 5-class sleep staging experiments.

```bash
cd datasets
./download_sleep_edf.sh
```
