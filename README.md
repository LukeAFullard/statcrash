# statcrash

**Crash tests for statistical methods.** Point it at any function that returns a p-value. It hunts for realistic
data in which there is nothing to find but the function says "significant" anyway, then boils that down to the
simplest case and a small data set you can check by hand.

```python
import statcrash, scipy.stats as st

print(statcrash.crash_test(st.cramervonmises_2samp))
```

```text
cramervonmises_2samp: FALSE ALARMS on everyday data
  design: two-sample (worked out from behaviour); null: both groups come from the same population
  plain data (n1=30, n2=30): false alarms 4.4% of the time at the 5% level (99% CI 3.4% to 5.5%)
  all kinds of data tried, on average: false alarms 40% of the time (99% CI 30% to 50%)
  finds a very large shift 100% of the time, spread 100% of the time

  Problem 1, on everyday data
    simplest case: n1=30, n2=80, lowest 50% recorded as one value
      false alarms 100% of the time at the 5% level (99% CI 100% to 100%)
      ...
    see for yourself: reports p = 3.2e-05, but the exact permutation answer is p = 0.121
      ...
```

It can also check a [whole analysis on your own table](#check-your-whole-analysis-on-your-own-table), from raw data to p-value.

You do not describe the method. statcrash works out what it tests from how it behaves: does the answer change when
the pairs are broken up, when the order is shuffled, when a constant is added?

## Why

The usual check of a new test is one simulation: normal data, n = 30, does about 5% come out significant? Many
methods pass that and fail on the data people really have: rounded values, results below a detection limit, skew,
unequal groups. Choosing those cases by hand means you only find the problems you already thought of.

## Install

```bash
pip install .
```

numpy is the only dependency. Python 3.10 or newer. Runs in parallel on Linux and macOS, and serially on Windows.

## Use

```python
import statcrash
from statcrash import crash_test, assert_calibrated, repair, scan

crash_test(f)                                     # hunt, and report in plain language
crash_test(f, assumes=("normal",))                # judge it only inside its own stated limits
crash_test(f, "series", handles=("memory",))      # it claims to cope with autocorrelation: check that
crash_test(f, "population", interval=True, truth=statcrash.truth.median)   # a 95% interval instead

assert_calibrated(f)                              # one line in a test suite
exact = repair(f)                                 # a corrected version of a broken test; no code changes
scan(module)                                      # everything in a module that returns a named p-value
```

```bash
statcrash scipy.stats:ansari
statcrash mypackage.tests --scan --json results.json
```

If the arguments are not plain arrays, wrap the call:
`crash_test(lambda x: MannKS.trend_test(x, dates[:len(x)]).p, "series")`.

| Design | Called as | Nothing to find means |
|---|---|---|
| `two-sample` | `f(a, b)` | both groups come from the same population |
| `k-sample` | `f(a, b, c, ...)` | all groups come from the same population |
| `paired` | `f(a, b)` | within a pair, either value could have come first |
| `association` | `f(x, y)` | x and y are independent |
| `centre` | `f(x)` | the population is symmetric about zero |
| `normality` | `f(x)` | the data are normal |
| `series` | `f(x)` in time order | nothing changes over time |
| `table` | `f([[a, b], [c, d]])` | the event is equally likely in both groups |

You can add your own: a `Design` is a generator, its axes, and (optionally) a fair way to rearrange the data. See
`audit/trend_and_tide.py` for one that asks "is this year unusual for this site?".

## Check your whole analysis on your own table

A test can be sound and the analysis around it still wrong: samples from one site or one year counted as separate
evidence, outliers dropped first, the test picked after a look at the data. `check_analysis` runs *all* of it, from
table to p-value, on your own data.

```python
import statcrash as sc

def my_analysis(table):                 # whatever you do now: filter, transform, choose a test
    ...
    return p

report = sc.check_analysis(
    {"what I do now": my_analysis, "yearly medians": other_analysis},   # one function, or several to compare
    data=table,                         # a DataFrame, or a dict of arrays
    no_effect="period",                 # the column whose effect you are testing
    keep_together="year",               # rows that are not separate evidence
)
print(report)
```

It scrambles the `no_effect` column, so there is nothing left to find, and runs everything again, up to 2,000 times. This is a
real stream record from Ohio (271 samples, 16 years). The analysis was a Mann-Whitney test, done three ways:

```text
Whole-analysis check: 1 of 3 analyses are sound on this table
  table: 271 rows; outcome: value (worked out from behaviour)
  scrambled 2,000 times: period
  what moves: whole years (16: 8 'after', 8 'before'); 12,870 arrangements

  Analysis         False alarms          Verdict    Your table    Fair p   Finds 80% of the time
  all samples      39% (25% to 50%)      TOO MANY   p = 2.9e-05   0.050    -
  season removed   41% (25% to 47%)      TOO MANY   p = 0.00014   0.103    -
  yearly medians   4.0% (4.0% to 4.8%)   fine       p = 0.028     0.030    114% rise

  False alarms: how often it reports p <= 0.05 when there is nothing to find. About 5% is right. In brackets: the range for
  tables like this one, since 16 blocks only show roughly how much blocks differ.
  Fair p: how often scrambled copies look at least as striking as your table.
  Finds: known changes were planted in value in rows where period is 'after'. Given for sound analyses only.

  Running all 3 and reporting the smallest p-value: 47% false alarms.

  WARNING: neighbouring blocks resemble each other (correlation 0.38),
    so the true false-alarm rate may be higher than shown. Try longer blocks.

  Best choice here: 'yearly medians'. It keeps its promise, and no other does.

  13 s
```

**What it tells you**

| Column | Meaning |
|---|---|
| False alarms | How often the analysis reports p <= 0.05 when nothing is there. In brackets, the range for tables like yours: a few blocks only show roughly how much blocks differ. |
| Verdict | *fine*: sound across that whole range. *TOO MANY*: not sound anywhere in it. *unclear*: your table cannot tell. |
| Fair p | The share of scrambled tables that look at least as striking as yours. Valid whatever the analysis does, if whole blocks could equally well have traded places. |
| Finds 80% of the time | The smallest change it reliably detects. Known changes are planted in the scrambled tables to find out. Given for sound analyses only. |

**`keep_together` matters most.** Leave it out and single rows are scrambled, which makes almost any analysis look fine. So
the table is searched for sites, years, months or other columns whose rows resemble each other, and you are warned.
It is still your call: only you know which rows are separate evidence.

| What you test | `no_effect` | `keep_together` |
|---|---|---|
| Treatment given to whole sites | `"treatment"` | `"site"` |
| Before and after a date | `"period"` | `"year"` (taken from the date column) |
| Trend over time | `"date"` | `"year"`: whole years change places |
| Trend at several sites | `"date"` | `"year"`: a year moves as a whole, for all sites, since sites share their weather |
| Groups compared inside each site | `"group"` | `"site"`: group names are exchanged site by site |
| Link with a measured quantity | `"flow"` | whatever groups the samples |

`sc.repair_analysis(my_analysis, "period", "year")` returns a version of your analysis that gives the fair p-value. It makes any
analysis sound, but not more sensitive than one that was sound to begin with.

## What the verdicts mean

| Verdict | Meaning |
|---|---|
| **FALSE ALARMS even on ideal data** | Too many false alarms on bell-shaped, unrounded data. Close to a bug, whatever the method. |
| **FALSE ALARMS on everyday data** | Fine on ideal data, but over the limit on average once ties, skew, nondetects and lopsided groups are mixed in. May be a bug or a known limit. |
| **FALSE ALARMS in particular cases** | Sound on average, but not in the combination shown. Check whether your data look like it. |
| **BLIND** | Misses even an enormous effect. |
| **INCONSISTENT** | The answer changes when only the units, the order or the container of the data changed. |
| **OVERCAUTIOUS** | Safe, but uses less than half of the false alarms it is allowed, so it misses real effects. Not a failure. |
| **no problem found** | Nothing found *in the kinds of data tried*. Not a proof. |

"Too many" means above 7.5% at the 5% level (Bradley's 1978 liberal criterion) or above 2% at the 1% level.

## How it works

1. **Hunt.** An evolutionary search over sample sizes, shapes, rounding, nondetects and so on spends its simulations
   where the false-alarm rate looks worst. It covers ideal data first, then everyday data.
2. **Shrink.** Every unusual feature that is not needed for the failure is removed.
3. **Confirm.** The case is run again on fresh data. The decision uses e-values, evidence that stays valid however
   often it is looked at, so a sound method is wrongly accused in fewer than 1 run in 1,000.
4. **Put it in proportion.** The false-alarm rate is averaged over random everyday conditions, so a flaw in one corner is
   not mistaken for a method that fails everywhere.
5. **Show.** It searches for a small data set where the reported p-value is plainly wrong. The right answer comes
   from permutation, using the function's *own p-value* as the measure of surprise. That is exact for any function,
   and it is also how `repair` works.
6. **Consistency.** Changing units, order or adding a constant should never matter. Properties such as symmetry
   matter for some methods only, and the function's own behaviour shows which.

## Does it work?

Every number here is reproduced by a script in `validation/` or `audit/`.

**It does not cry wolf.** 300 runs on ten methods that are provably exact: 0 accusations
(`false_accusations.py`).

**It finds planted bugs.** Correct tests were broken one small edit at a time (`planted_bugs.py`). The second set was
never used to tune the tool. "Matters" means the edit changes the 5% verdict on
more than 2% of data sets with nothing to find.

| | Bugs that matter | Usual check | statcrash |
|---|---|---|---|
| Set used while building it (8 tests) | 153 | 129 (84%) | 142 (93%) |
| **Held-out set (6 tests)** | 149 | 127 (85%) | **145 (97%)** |

For edits that matter less, it noticed 23 of 49 on the held-out set, against 7 for the usual check. The rest barely
change the answer.

**What it finds on made-up data happens with real measurements.** USGS nutrient records were each split in two at random,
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

**Whole analyses are judged correctly.** `validation/whole_analysis.py` makes 160 tables from known recipes, half of them with a real effect, and
compares what `check_analysis` says about one table with what happens on 1,000 fresh ones. None of these tables was used while building it.

| | Analyses | Called sound | Called unclear | Accused |
|---|---|---|---|---|
| True false-alarm rate 12% or more | 84 | **0** | 27 | 57 |
| Sound (below 7.5%) | 262 | 189 | 73 | **0** |

- The range it gives holds the true rate 84% of the time (the aim is 90%).
- Changes it says are found 80% of the time were found 84% of the time, between 72% and 96% in most cases.
- Repaired analyses are sound, and find about as much as a test done block by block (`validation/repaired_power.py`).

**On real records it matters.** 166 USGS records from Missouri, Kansas and North Carolina, not used while building it. Did the second half of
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

## What is in this folder

| Folder | Contents |
|---|---|
| `src/statcrash`, `tests` | the package and its tests |
| `validation` | how the tool itself was checked: planted bugs, methods known to be sound, and whole analyses on tables with known answers |
| `audit` | results for 82 public methods and settings, MannKS and tide_lite; trend tests on series with memory; the Cramér-von Mises fix; an idea for MannKS; whole analyses on 166 real records |
| `drafts` | a report for SciPy about the Cramér-von Mises fault, not posted |
| `page` | the results page and the script that builds it |

## Limits

- **It tests what you point it at, on the data it can imagine.** "No problem found" is not a certificate.
- **The worked-out purpose is a guess.** Read the "null" line. A unit-root test, for example, rejects "nothing changes
  over time" for good reason.
- **Small errors are let through on purpose.** A 6% false-alarm rate is not reported.
- **Power is only checked crudely.** It notices a test that finds nothing, not one that is 10% less sensitive.
- **Slow functions limit the hunt.** At 3 seconds a call, a full hunt takes hours.
- **`repair` needs exchangeable data.** It is not valid for series with memory or a season, and refuses normality tests.

For `check_analysis` in particular:

- **It is only as good as `keep_together`.** Scrambling assumes that whole blocks could have traded places if nothing had
  changed. If neighbouring years resemble each other, that is not quite true. It warns, but cannot correct for it.
- **Few blocks say little.** With 10 to 25 blocks and mild differences between them, "unclear" is often the only honest answer.
- **Yes/no outcomes with a large real effect** are harder: taking the effect out also hides part of the difference between
  blocks, so the rate can read too low.
- **It runs the analysis thousands of times.** At 1 second a run, allow 2 to 5 minutes on four cores, or set `runs=`.

## Related work

[Hypothesis](https://hypothesis.readthedocs.io) searches for inputs that break a rule, but a false-alarm rate is not a
property of any single input. [imprint](https://arxiv.org/abs/2212.10042) proves bounds on the error rate over a grid
of parameters that you define. Metamorphic testing has been applied to
[regression software](https://arxiv.org/abs/2108.07584). A short literature search found no tool that combines a hunt
over data conditions with guaranteed confirmation, but it was a search, not a review.

## Real data addresses

Ohio is state 39, Virginia 51 and Iowa 19. Missouri is 29, Kansas 20 and North Carolina 37.

```text
https://www.waterqualitydata.us/data/Result/search?statecode=US%3A39&siteType=Stream&pCode=00608&pCode=00671&startDateLo=01-01-2005&startDateHi=12-31-2020&providers=NWIS&mimeType=csv&zip=no&dataProfile=resultPhysChem
```

## Licence

MIT.
