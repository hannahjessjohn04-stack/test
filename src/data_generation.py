from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
START_YEAR = 1990
END_YEAR = 2024

INDUSTRIES = [
    "Power",
    "Transportation",
    "Manufacturing",
    "Agriculture",
    "Buildings",
]


def generate_industry_data() -> pd.DataFrame:
    rows = []
    years = np.arange(START_YEAR, END_YEAR + 1)

    industry_configs = {
        "Power": {"base": 180, "growth": 1.25, "efficiency_decay": -0.03, "noise": 5.0},
        "Transportation": {"base": 140, "growth": 0.95, "efficiency_decay": -0.01, "noise": 4.0},
        "Manufacturing": {"base": 120, "growth": 0.75, "efficiency_decay": -0.02, "noise": 3.5},
        "Agriculture": {"base": 95, "growth": 0.45, "efficiency_decay": -0.005, "noise": 2.5},
        "Buildings": {"base": 85, "growth": 0.6, "efficiency_decay": -0.015, "noise": 2.8},
    }

    for industry in INDUSTRIES:
        cfg = industry_configs[industry]
        for i, year in enumerate(years):
            industrial_output_index = 100 + 1.7 * i + RNG.normal(0, 3)
            clean_energy_share = max(2, min(65, 3 + 1.6 * i + RNG.normal(0, 2.2)))
            policy_stringency = max(10, min(95, 25 + 1.2 * i + RNG.normal(0, 3)))

            base_trend = cfg["base"] + cfg["growth"] * i
            mitigation = cfg["efficiency_decay"] * i * clean_energy_share * 0.5
            policy_effect = -0.08 * policy_stringency
            emissions = base_trend + mitigation + policy_effect + RNG.normal(0, cfg["noise"])
            emissions = max(25, emissions)

            rows.append(
                {
                    "year": year,
                    "industry": industry,
                    "industrial_output_index": round(industrial_output_index, 2),
                    "clean_energy_share_pct": round(clean_energy_share, 2),
                    "policy_stringency_index": round(policy_stringency, 2),
                    "ghg_emissions_mtco2e": round(emissions, 2),
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = generate_industry_data()
    dataset.to_csv(output_dir / "industrial_emissions.csv", index=False)
    print(f"Generated dataset with {len(dataset)} rows at data/industrial_emissions.csv")


if __name__ == "__main__":
    main()
