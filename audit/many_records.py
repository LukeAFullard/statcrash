"""The records of whole_analysis.py once more, now all together: one verdict instead of one for each record.

    python audit/many_records.py <folder with .csv files>
"""
import glob
import sys
import warnings

import whole_analysis as w

import statcrash as sc

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    recs = dict(r for f in sorted(glob.glob(sys.argv[1] + "/*.csv")) for r in w.records(f))
    print(sc.check_analysis(w.TESTS, recs, "period", "year", outcome="value", seconds=120))
