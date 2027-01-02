"""Checks the claims of a news story about New Zealand's road deaths in 2026, using nz_road_deaths.csv.

On 1 January 2027 NZ Police said that 311 people died on the roads in 2026, 40 more than in 2025, "a concerning reversal of the progress
made in recent years", and the first annual increase since 2022 (RNZ, 1News and others reported it). Is that right, and is it a reversal?

Where the numbers come from:
- 2010 to 2024: the Ministry of Transport's final yearly counts (Death on NZ roads since 1921, and the annual crash statistics).
- 2025: the Ministry's provisional count, 271 (https://www.transport.govt.nz/statistics-and-insights/safety-road-deaths).
- 2026: the provisional count in the Police statement. The Ministry's page had not yet been updated for 2026 when this was written.
The last two years may still change, and the earlier years are final, so the comparison is not quite like for like.

Run it from the statcrash folder: python examples/nz_road_deaths.py
"""
from pathlib import Path

import pandas as pd

import statcrash as sc

SOURCE = sc.Source("NZ Ministry of Transport, road deaths (2026 from the NZ Police statement of 1 Jan 2027)",
                   url="https://www.transport.govt.nz/statistics-and-insights/safety-road-deaths", provisional=(2025, 2026),
                   retrieved="2027-01-01")

CLAIMS = [
    "Road deaths rose by 15% in 2026",       # 311, "40 more than 2025"
    "Road deaths are up 15% since 2025",     # the same change, told as a start and an end
    "Road deaths are down 18% since 2018",   # what the same table says when the start is the peak
    # The next two need other tables: the deaths by speed limit and by cause, for 2026. The Ministry had not published them.
    {"claim": "Over 50% of fatal crashes in 2026 were on roads with a limit of 80 km/h or more", "data": None,
     "why": "needs the 2026 table of deaths by speed limit, which was not yet published"},
    {"claim": "Over 60% of fatal crashes in 2026 were a result of excessive or inappropriate speed", "data": None,
     "why": "needs the 2026 table of contributing factors; the Ministry counts speed differently (about 30% of fatal crashes in 2022 to 2024)"},
]

if __name__ == "__main__":
    table = pd.read_csv(Path(__file__).with_name("nz_road_deaths.csv"))      # columns: year, deaths
    report = sc.check_article(CLAIMS, table, source=SOURCE, title="NZ road deaths in 2026, a story about the Police statement")
    print(report)
    # report.save("road-deaths.json") keeps it as data; report.rows[0].report is the full check_claim report of the first claim
