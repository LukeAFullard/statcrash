"""The pictures in the guides:  python docs/images/make.py"""

from pathlib import Path

import pandas as pd

import statcrash as sc

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent.parent / "examples"


def pictures():
    ice, states = pd.read_csv(EXAMPLES / "sea_ice.csv"), pd.read_csv(EXAMPLES / "state_income.csv")
    return {"sea-ice.svg": sc.check_claim("Arctic sea ice is up more than 30% since 2012", ice).chart(),
            "maine.svg": sc.check_claim("Household income in Maine is up 42% since 2015", states, by="state").chart()}


if __name__ == "__main__":
    for name, chart in pictures().items():
        print(chart.save(HERE / name))
