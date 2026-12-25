"""Copy the sample series into the web demo and record what Python makes of them.

    python tools/export_demo.py

Writes docs/data/*.csv (the same files as in data/) and tests/web/expected.json, which the
browser's forecasts, backtests and searches are compared with. Takes about a minute.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from forecast import HoltWinters, compare, default_models, infer_season_length, mae, read_csv, rolling_origin
from forecast.models import SeasonalNaive
from forecast.tune import auto, tune_holt, tune_holt_winters

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    target = ROOT / "docs" / "data"
    target.mkdir(parents=True, exist_ok=True)
    expected: dict[str, dict] = {}
    for name, horizon, initial, step in (("monthly-sales", 6, 36, 3), ("daily-traffic", 7, 180, 14)):
        shutil.copyfile(ROOT / "data" / f"{name}.csv", target / f"{name}.csv")
        series = read_csv(ROOT / "data" / f"{name}.csv")
        season, values = infer_season_length(series), series.values
        settings = {"horizon": horizon, "initial": initial, "step": step}
        league = compare(default_models(season), values, season_length=season, **settings)
        slid = rolling_origin(default_models(season)[-1], values, season_length=season, expanding=False, **settings)
        fitted = default_models(season)[-1].fit(values)
        expected[name] = {
            "season": season, "count": len(values), "settings": settings,
            "league": [[r.model, {k: v for k, v in r.scores.items() if k != "mape"}, r.folds[1].predicted] for r in league],
            "sliding": slid.scores["mae"], "level": fitted._level, "trend": fitted._trend, "factors": fitted._season,
            "ahead": {m.name: m.fit(values).predict(14) for m in default_models(season)},
        }

    monthly = read_csv(ROOT / "data" / "monthly-sales.csv").values
    train, test = monthly[:60], monthly[60:]
    picked = auto(monthly, season_length=12, horizon=12)
    expected["auto"] = {"parameters": picked.parameters, "score": picked.score, "forecast": picked.model.predict(12)}
    expected["tune"] = {
        str(h): {"parameters": t.parameters, "score": t.score, "held_out": mae(test, t.model.predict(12))}
        for h in (1, 12) for t in [tune_holt_winters(train, season_length=12, horizon=h)]
    }
    expected["defaults_held_out"] = mae(test, HoltWinters(season_length=12).fit_predict(train, 12))
    expected["baseline_held_out"] = mae(test, SeasonalNaive(season_length=12).fit_predict(train, 12))
    plain = tune_holt(train, season_length=1, horizon=3)
    expected["holt"] = {"parameters": plain.parameters, "score": plain.score}
    daily = read_csv(ROOT / "data" / "daily-traffic.csv").values[-240:]
    week = auto(daily, season_length=7, horizon=14)
    expected["daily_auto"] = {"parameters": week.parameters, "score": week.score, "forecast": week.model.predict(14)}

    path = ROOT / "tests" / "web" / "expected.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(expected, indent=1) + "\n", encoding="utf-8")
    print(f"wrote 2 files to {target.relative_to(ROOT)} and {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
