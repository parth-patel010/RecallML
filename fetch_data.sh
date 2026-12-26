#!/usr/bin/env bash
# Downloads the three public datasets and verifies checksums.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
cd data
dl() { [ -f "$2" ] || curl -sSfL -o "$2" "$1"; }
dl https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data adult.data
dl https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test adult.test
# ULB Credit Card Fraud (Kaggle mlg-ulb/creditcardfraud) via its open OpenML mirror, dataset id 1597
dl https://openml.org/data/v1/download/1673544/creditcard.arff creditcard.arff
# California Housing (Pace & Barry 1997, StatLib) via OpenML dataset id 537 ("houses")
dl https://openml.org/data/v1/download/52649/houses.arff houses.arff
sha256sum -c ../configs/data.sha256
