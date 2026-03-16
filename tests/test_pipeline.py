from pathlib import Path

from src.analysis import compute_global_trend, industry_slopes, load_data, train_random_forest
from src.data_generation import generate_industry_data


def test_data_generation_shape():
    df = generate_industry_data()
    assert set(df.columns) == {
        "year",
        "industry",
        "industrial_output_index",
        "clean_energy_share_pct",
        "policy_stringency_index",
        "ghg_emissions_mtco2e",
    }
    assert len(df) == 35 * 5


def test_analysis_functions(tmp_path: Path):
    df = generate_industry_data()
    data_path = tmp_path / "industrial_emissions.csv"
    df.to_csv(data_path, index=False)

    loaded = load_data(data_path)
    trend = compute_global_trend(loaded)
    slopes = industry_slopes(loaded)
    importances, rmse, r2 = train_random_forest(loaded)

    assert "slope" in trend and "p_value" in trend
    assert len(slopes) == 5
    assert not importances.empty
    assert rmse > 0
    assert -1 <= r2 <= 1
