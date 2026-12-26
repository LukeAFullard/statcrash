"""Claims of a well-known kind about public series, checked with check_claim. We wrote the sentences; they are not quotes.

    python audit/public_claims.py > audit/public_claims.txt

Downloads: September sea ice (NSIDC Sea Ice Index, G02135), global temperature (NASA GISTEMP yearly means, through datasets/global-temp),
carbon dioxide at Mauna Loa (NOAA GML), and unemployment in the United States (BLS, through FRED).
"""

import io
import subprocess

import pandas as pd

import statcrash as sc


def get(url, **options):
    text = subprocess.run(["curl", "-sSfL", "--max-time", "60", url], capture_output=True, text=True, check=True).stdout
    return pd.read_csv(io.StringIO(text), skipinitialspace=True, **options)


ice = get("https://noaadata.apps.nsidc.org/NOAA/G02135/north/monthly/data/N_09_extent_v4.0.csv").rename(columns=str.strip)
ice = ice[ice.extent > 0].set_index("year").extent.rename("September sea ice")
heat = get("https://raw.githubusercontent.com/datasets/global-temp/main/data/annual.csv")
heat = heat[heat.Source.str.lower() == "gistemp"].set_index("Year").Mean.rename("temperature")
co2 = get("https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_annmean_mlo.csv", comment="#").set_index("year")["mean"].rename("CO2")
jobs = get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE")
jobs = pd.Series(jobs.UNRATE.to_numpy(), index=pd.to_datetime(jobs.observation_date), name="unemployment")

CLAIMS = [
    ("Arctic sea ice is up more than 30% since 2012", ice, {}),
    ("Arctic sea ice is up more than 30% since 2012", ice, {"said": 2013}),
    ("Arctic sea ice has fallen by a third since 1979", ice, {}),
    ("Arctic sea ice has halved since 1980", ice, {}),
    ("2012 was the lowest since 1979", ice, {}),
    ("There has been no warming since 1998", heat, {"said": 2012}),
    ("There has been no warming since 1998", heat, {}),
    ("The world has warmed by 0.8 degrees since 1970", heat, {}),
    ("2016 was the warmest year on record", heat, {"said": 2016}),
    ("CO2 is up 35% since 1960", co2, {}),
    ("CO2 has risen every year since 1960", co2, {}),
    ("Unemployment fell by 0.5 points in 2015", jobs, {}),
    ("Unemployment has fallen by more than 70% since April 2020", jobs, {}),
    ("Unemployment was at its lowest since 1969 in 2023", jobs, {}),
    ("Arctic sea ice has shrunk by 12% a decade since 1979", ice, {}),
    ("CO2 has risen by 2.5 a year since 2010", co2, {}),
    ("The biggest fall in sea ice on record was in 2012", ice, {}),
    ("Unemployment saw its biggest monthly rise on record in April 2020", jobs, {}),
    ("Unemployment rose to 14.8% in April 2020", jobs, {}),
    ("Unemployment was above 10% for the first time since 1983 in October 2009", jobs, {}),
]

print("The last year in the tables:", ", ".join(f"{s.name} {s.index[-1] if s is not jobs else s.index[-1].date()}" for s in (ice, heat, co2, jobs)), "\n")
for text, series, more in CLAIMS:
    r = sc.check_claim(text, series, **more)
    said = f" (said in {more['said']})" if more else ""
    print(f'"{text}"{said}\n   {" ".join(r.text().split(chr(10) + chr(10))[0].split())}\n   {r.to_dict()["fair"]}\n')
