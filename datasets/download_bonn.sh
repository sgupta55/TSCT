#!/bin/bash
# Download Bonn EEG dataset (Sets A, B, C, D, E)
mkdir -p bonn
cd bonn

# URLs for the subsets
urls=(
    "http://epilepsy.uni-freiburg.de/freiburg-seizure-prediction-project/eeg-database/set_a.zip"
    "http://epilepsy.uni-freiburg.de/freiburg-seizure-prediction-project/eeg-database/set_b.zip"
    "http://epilepsy.uni-freiburg.de/freiburg-seizure-prediction-project/eeg-database/set_c.zip"
    "http://epilepsy.uni-freiburg.de/freiburg-seizure-prediction-project/eeg-database/set_d.zip"
    "http://epilepsy.uni-freiburg.de/freiburg-seizure-prediction-project/eeg-database/set_e.zip"
)

for url in "${urls[@]}"; do
    echo "Downloading $url..."
    wget -q --show-progress "$url"
done

for f in *.zip; do
    echo "Extracting $f..."
    unzip -q "$f" -d "${f%.zip}"
done

echo "Bonn dataset download complete."
