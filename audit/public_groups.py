"""Claims about single states of the United States, checked against all states with check_claim(..., by=). We wrote the sentences; they are not quotes.

    python audit/public_groups.py > audit/public_groups.txt

Downloads, through FRED: real median household income (Census Bureau, a survey) and the unemployment rate (BLS) of the 50 states and DC.
The second part takes the state with the largest rise or fall for many start years, as somebody would who wants to make a point.
"""

import io
import multiprocessing as mp
import subprocess
from collections import Counter

import pandas as pd

import statcrash as sc

CODES = "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split()


def get(pattern):
    """{state: {date: number}} from FRED, twelve states at a time."""
    parts = []
    for i in range(0, len(CODES), 12):
        url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + ",".join(pattern.format(c) for c in CODES[i: i + 12])
        text = subprocess.run(["curl", "-sSfL", "--max-time", "60", url], capture_output=True, text=True, check=True).stdout
        part = pd.read_csv(io.StringIO(text), index_col=0)
        parts.append(part.set_axis(CODES[i: i + 12], axis=1))
    table = pd.concat(parts, axis=1)
    return table.set_axis(pd.to_datetime(table.index)).rename_axis("state", axis=1)


CLAIMS = [
    ("income", "Household income in ME is up 42% since 2015"),
    ("income", "Household income in ND rose 27% between 2000 and 2014"),
    ("income", "Household income in DC has risen by 75% since 1990"),
    ("income", "Household income in OH is up 21% since 2015"),
    ("income", "Household income in NV fell 9% between 2005 and 2015"),
    ("income", "Household income in ME is at a record high"),
    ("unemployment", "Unemployment in HI rose from 2.5% to 11.7% between 2019 and 2020"),
    ("unemployment", "Unemployment in NV more than tripled between 2019 and 2020"),
    ("unemployment", "Unemployment in OH rose by 3.7 points between 2019 and 2020"),
    ("unemployment", "Unemployment in NV has tripled between 2006 and 2010"),
    ("unemployment", "Unemployment in WV has halved since 1990"),
]


def check(job):
    table, text = job
    return text, sc.check_claim(text, table, by="columns")


if __name__ == "__main__":
    tables = {"income": get("MEHOINUS{}A672N"), "unemployment": get("{}UR")}
    with mp.Pool(4) as pool:
        for text, r in pool.imap(check, [(tables[k], text) for k, text in CLAIMS]):
            g = r.group
            print(f'"{text}"\n   {" ".join(r.text().split(chr(10) + chr(10))[0].split())}\n   '
                  + (f"Number {g.rank} of {g.n}" if g.rank else f"The same is true of {len(g.same)} others")
                  + (f". {r.to_dict()['fair'].split('. ')[1].rstrip('.')}" if g.average is not None else "")
                  + (f". The one that stands out most strays this far in {g.chance:.0%} of made-up tables" if g.chance is not None else "") + f". Answer: {g.answer}\n")
        for name, table in tables.items():
            y = table.groupby(table.index.year).mean()
            y = y[y.index < 2026]
            jobs = []
            for start in range(1990, 2021):
                change = y.iloc[-1] / y.loc[start] - 1
                for state in (change.idxmax(), change.idxmin()):
                    jobs.append((y, f"{name} in {state} is {'up' if change[state] > 0 else 'down'} {100 * abs(change[state]):.1f}% since {start}"))
            got = Counter(r.group.answer for _, r in pool.imap(check, jobs, chunksize=4))
            print(f"The states with the largest rise and the largest fall of {name} up to 2025, for every start from 1990 to 2020: {dict(got.most_common())}")
