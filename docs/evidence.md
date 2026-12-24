# The evidence that it works

Every number on this page comes from a script in `validation/` or `audit/`.

## `check_analysis`

### It judges whole analyses correctly

`validation/whole_analysis.py` makes 160 tables from known recipes, half of them with a real effect, and
compares what `check_analysis` says about one table with what happens on 1,000 fresh ones. None of these tables was used while building it.

| | Analyses | Called sound | Called unclear | Accused |
|---|---|---|---|---|
| True false-alarm rate 12% or more | 85 | **0** | 48 | 37 |
| Sound (below 7.5%) | 255 | 175 | 80 | **0** |

- The range it gives holds the true rate 80% of the time. The aim is 90%, so read it as a guide, not a guarantee.
- Changes it says are found 80% of the time were found 82% of the time, between 65% and 96% in most cases.
- Repaired analyses are sound, and find about as much as a test done block by block (`validation/repaired_power.py`).

### It also works for words, categories and values such as `<0.5`

`validation/words_and_limits.py` does the same with 75 more tables, in which results are written as yes and no, as three categories, or as numbers
with a limit.

| | Analyses | Called sound | Called unclear | Accused |
|---|---|---|---|---|
| True false-alarm rate 12% or more | 35 | **0** | 17 | 18 |
| Sound (below 7.5%) | 113 | 92 | 21 | **0** |

- The range holds the true rate 83% of the time.
- The fair p-value is fair: in 600 tables of each kind with nothing to find, it was 0.05 or less in 5.2%, 6.3% and 5.0%.
- Changes it says are found 80% of the time were found 81% of the time, between 61% and 98% in most cases.

### It matters on real records

166 USGS records from Missouri, Kansas and North Carolina, not used while building it. Did the second half of
the record differ from the first? (`audit/whole_analysis.py`)

| Analysis | False alarms, mean | Records with p <= 0.05 | Of those, fair p <= 0.05 |
|---|---|---|---|
| Mann-Whitney on all samples | **17%** | 90 | 63 |
| Outliers removed, logs, normality check, then a test | **17%** | 89 | 64 |
| Season removed, then Mann-Whitney | **19%** | 86 | 57 |
| Yearly medians, then Mann-Whitney | 4.1% | 60 | 58 |

When `keep_together="year"` was left out, all three row-by-row analyses looked sound (5.0%). The tool warned about years in 39 of the 39
records where Mann-Whitney's rate with whole years was 25% or more, in 19 of 30 where it was 15% to 25%, and asked about years in
all the others.

## `crash_test`

Every number here is reproduced by a script in `validation/` or `audit/`.

### It does not accuse sound tests

300 runs on ten methods that are provably exact: 0 accusations
(`false_accusations.py`).

### It finds planted bugs

Correct tests were broken one small edit at a time (`planted_bugs.py`). The second set was
never used to tune the tool. "Matters" means the edit changes the 5% verdict on
more than 2% of data sets with nothing to find.

| | Bugs that matter | Usual check | statcrash |
|---|---|---|---|
| Set used while building it (8 tests) | 153 | 129 (84%) | 142 (93%) |
| **Held-out set (6 tests)** | 149 | 127 (85%) | **145 (97%)** |

For edits that matter less, it noticed 23 of 49 on the held-out set, against 7 for the usual check. The rest barely
change the answer.

### What it finds on made-up data happens with real measurements

USGS nutrient records were each split in two at random,
so there is no real difference (`audit/real_data.py`, compared with `audit/predicted.py`). Mean false alarms at the 5% level:

| SciPy test | Made-up data | Virginia, Iowa 20/80 | Virginia, Iowa 50/50 | Ohio 20/80 | Ohio 50/50 |
|---|---|---|---|---|---|
| Cramér-von Mises | **33%** | **60%** | 4.6% | **42%** | 5.1% |
| Epps-Singleton | **20%** | **14%** | 5.0% | **15%** | 5.3% |
| Ansari-Bradley | **12%** | 8.3% | **15%** | 4.7% | 5.9% |
| Fligner-Killeen | 7.6% | 8.3% | 8.1% | **11%** | **12%** |
| Mann-Whitney | 5.2% | 4.7% | 4.9% | 5.2% | 4.9% |
| Mood | 4.8% | 4.7% | 4.7% | 4.8% | 5.1% |
| Levene | 4.6% | 4.7% | 3.9% | 4.8% | 4.3% |
| Cramér-von Mises, fixed | 4.1% | 3.4% | 3.4% | 4.5% | 4.3% |
| Kolmogorov-Smirnov | 3.1% | 2.3% | 2.0% | 3.2% | 2.9% |

The four tests over the 7.5% limit on made-up data are the four that went over it on the Virginia and Iowa records. Ohio had been
looked at while the tool was being finished; Virginia and Iowa were downloaded afterwards. "Fixed" is the correction in
`audit/cvm_fixed.py`. The data come from the [Water Quality Portal](https://www.waterqualitydata.us/); the addresses are at
the end of this page.

## Real data addresses

Ohio is state 39, Virginia 51 and Iowa 19. Missouri is 29, Kansas 20 and North Carolina 37.

```text
https://www.waterqualitydata.us/data/Result/search?statecode=US%3A39&siteType=Stream&pCode=00608&pCode=00671&startDateLo=01-01-2005&startDateHi=12-31-2020&providers=NWIS&mimeType=csv&zip=no&dataProfile=resultPhysChem
```
