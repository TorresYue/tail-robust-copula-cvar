from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
COMPARISON_DIR = OUTPUTS_DIR / "comparison"


def read_original_metrics() -> pd.DataFrame:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(PROJECT_ROOT),
            "show",
            "original-course-project:outputs/tables/full_sample_performance.csv",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return pd.read_csv(io.StringIO(result.stdout), index_col=0)


def main() -> None:
    paths = {
        "original_course": None,
        "code_current": OUTPUTS_DIR / "tables" / "full_sample_performance.csv",
        "ppt_legacy": OUTPUTS_DIR / "experiments" / "ppt_legacy" / "tables" / "full_sample_performance.csv",
    }
    frames = []
    for experiment, path in paths.items():
        table = read_original_metrics() if path is None else pd.read_csv(path, index_col=0)
        table.insert(0, "experiment", experiment)
        frames.append(table.reset_index())

    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(frames, ignore_index=True).set_index(["experiment", "strategy"])
    combined.to_csv(COMPARISON_DIR / "configuration_comparison.csv")

    focus_metrics = [
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "max_drawdown",
        "historical_cvar_95",
        "average_monthly_turnover",
    ]
    focus = combined[focus_metrics]
    focus.to_csv(COMPARISON_DIR / "configuration_comparison_focus.csv")

    code = focus.xs("code_current")
    ppt = focus.xs("ppt_legacy")
    delta = ppt - code
    delta.to_csv(COMPARISON_DIR / "ppt_legacy_minus_code_current.csv")

    config_paths = {
        "code_current": OUTPUTS_DIR / "experiment_config.json",
        "ppt_legacy": OUTPUTS_DIR / "experiments" / "ppt_legacy" / "experiment_config.json",
    }
    config_rows = []
    for experiment, path in config_paths.items():
        row = json.loads(path.read_text(encoding="utf-8"))
        row["experiment"] = experiment
        config_rows.append(row)
    pd.DataFrame(config_rows).set_index("experiment").to_csv(COMPARISON_DIR / "experiment_configurations.csv")

    print("Saved:", COMPARISON_DIR / "configuration_comparison.csv")
    print("\nMain t-Copula CVaR comparison:")
    print(focus.xs("t-Copula CVaR", level="strategy").round(4).to_string())


if __name__ == "__main__":
    main()
