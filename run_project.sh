#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

python -m pip install -r requirements.txt
python src/generate_data.py
python src/kpi_analysis.py
python src/model.py
python -m streamlit run dashboard/app.py