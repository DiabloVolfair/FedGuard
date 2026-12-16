#!/usr/bin/env bash
# Downloads FedGuard datasets from Kaggle into data/raw/.
# Needs a Kaggle API token in ~/.kaggle/access_token (or legacy ~/.kaggle/kaggle.json), see README step 3.
#
# Usage:
#   bash scripts/download_data.sh            # PaySim + Credit Card (default)
#   bash scripts/download_data.sh paysim     # only PaySim
#   bash scripts/download_data.sh ieee       # IEEE-CIS (optional, large; accept rules on Kaggle first)
#   bash scripts/download_data.sh sparkov    # Sparkov card transactions (Phase 8d)
#   bash scripts/download_data.sh baf        # Bank Account Fraud, Base variant (Phase 8d)
#   bash scripts/download_data.sh more       # sparkov + baf
set -euo pipefail

cd "$(dirname "$0")/.."
RAW=data/raw
mkdir -p "$RAW"

if ! command -v kaggle >/dev/null 2>&1; then
  echo "kaggle CLI not found. Activate the virtual env first: source .venv/bin/activate"
  exit 1
fi
if [ ! -f "$HOME/.kaggle/kaggle.json" ] && [ ! -f "$HOME/.kaggle/access_token" ] \
   && [ -z "${KAGGLE_API_TOKEN:-}" ] && [ -z "${KAGGLE_USERNAME:-}" ]; then
  echo "No Kaggle token found. Save your API token to ~/.kaggle/access_token (see README step 3)."
  exit 1
fi

get_paysim() {
  echo ">> PaySim (~180 MB zipped, ~470 MB CSV)"
  kaggle datasets download -d ealaxi/paysim1 -p "$RAW/paysim" --unzip
}
get_creditcard() {
  echo ">> Kaggle Credit Card Fraud (~70 MB zipped)"
  kaggle datasets download -d mlg-ulb/creditcardfraud -p "$RAW/creditcard" --unzip
}
get_ieee() {
  echo ">> IEEE-CIS Fraud Detection (~120 MB zipped, ~1.3 GB CSV)"
  echo "   You must accept the competition rules first: https://www.kaggle.com/competitions/ieee-fraud-detection/rules"
  mkdir -p "$RAW/ieee"
  kaggle competitions download -c ieee-fraud-detection -p "$RAW/ieee"
  (cd "$RAW/ieee" && unzip -o -q ieee-fraud-detection.zip && rm ieee-fraud-detection.zip)
}

get_sparkov() {
  echo ">> Sparkov simulated card transactions (~200 MB zipped, ~500 MB CSV, 1.85M rows)"
  kaggle datasets download -d kartik2112/fraud-detection -p "$RAW/sparkov" --unzip
}
get_baf() {
  # Only the Base variant (Base.csv, ~1M rows); the full download has 6 variants (~3 GB unzipped).
  echo ">> Bank Account Fraud (NeurIPS 2022), Base variant (~200 MB zipped, ~210 MB CSV, 1M rows)"
  mkdir -p "$RAW/baf"
  kaggle datasets download -d sgpjesus/bank-account-fraud-dataset-neurips-2022 -f Base.csv -p "$RAW/baf"
  if [ -f "$RAW/baf/Base.csv.zip" ]; then (cd "$RAW/baf" && unzip -o -q Base.csv.zip && rm Base.csv.zip); fi
}

case "${1:-default}" in
  paysim)     get_paysim ;;
  creditcard) get_creditcard ;;
  ieee)       get_ieee ;;
  sparkov)    get_sparkov ;;
  baf)        get_baf ;;
  more)       get_sparkov; get_baf ;;
  all)        get_paysim; get_creditcard; get_sparkov; get_baf; get_ieee ;;
  default)    get_paysim; get_creditcard ;;
  *) echo "Unknown option: $1 (use paysim | creditcard | sparkov | baf | more | ieee | all)"; exit 1 ;;
esac

echo "Done. Files are in $RAW/"
