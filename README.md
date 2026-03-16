# Industrialization Synthesis Report Project

This project builds an end-to-end climate analysis workflow from scratch for a BA/Data Analyst style portfolio project.

## What it does

- Generates a structured industry emissions dataset (1990-2024)
- Uses `pandas`, `numpy`, `scipy`, and `matplotlib` for aggregation, trend analysis, and visualization
- Runs statistical significance tests on greenhouse gas trends
- Trains a Random Forest regressor to estimate feature importance by industry/indicator
- Synthesizes findings with three independently written 2024 studies on:
  - Sea level
  - Global temperature
  - Hurricane intensity
- Produces figures and a written report in Markdown

## Project structure

- `src/data_generation.py`: create reproducible synthetic emissions dataset
- `src/analysis.py`: statistical tests, model training, visualization, and report generation
- `studies/*.md`: three independent mini studies (2024)
- `reports/industrialization_synthesis_report.md`: generated synthesis report
- `figures/*.png`: generated visualizations

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/data_generation.py
python src/analysis.py
```

## Output

Running the scripts creates:

- `data/industrial_emissions.csv`
- `figures/emissions_over_time.png`
- `figures/industry_contributions_2024.png`
- `reports/industrialization_synthesis_report.md`

## Notes

- Dataset is synthetic but structured to reflect realistic directional patterns.
- Random seeds are fixed for reproducibility.
