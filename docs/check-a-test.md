# Check a test

Use this when you wrote a statistical test, or want to know whether one from a package is reliable.

**On this page:** [run it](#run-it) · [read the report](#read-the-report) · [the verdicts](#the-verdicts) ·
[if it guesses wrong](#if-it-guesses-wrong) · [other things you can do](#other-things-you-can-do)

## Run it

```python
import scipy.stats as st
import statcrash as sc

print(sc.crash_test(st.cramervonmises_2samp))
```

Any function that takes arrays and returns a p-value will do. If yours takes other arguments, wrap it:
`sc.crash_test(lambda x: my_test(x, option=3).p)`.

## Read the report

```text
cramervonmises_2samp: FALSE ALARMS on everyday data
  design: two-sample (worked out from behaviour); null: both groups come from the same population
  plain data (n1=30, n2=30): false alarms 4.4% of the time at the 5% level (99% CI 3.3% to 5.7%)
  all kinds of data tried, on average: false alarms 38% of the time (99% CI 27% to 49%)
  finds a very large shift 100% of the time, spread 100% of the time

  Problem 1, on everyday data
    simplest case: n1=30, n2=80, lowest 50% recorded as one value
      false alarms 100% of the time at the 5% level (99% CI 100% to 100%)
    worst case found: n1=30, n2=80, skewed data, values rounded to 1 SD (ties), lowest 70% recorded as one value
      false alarms 100% of the time at the 5% level (99% CI 100% to 100%)
    by n1: 8: 100%  10: 100%  12: 100%  15: 100%  20: 100%  30: 100%  50: 37%  80: 5.0%  120: 38%  200: 100%
    by n2: 8: 100%  10: 86%  12: 44%  15: 25%  20: 10%  30: 4.8%  50: 21%  80: 100%  120: 100%  200: 100%
    by floor: 0: 3.2%  0.1: 5.2%  0.3: 27%  0.5: 100%  0.7: 100%
    see for yourself: reports p = 3.2e-05, but the exact permutation answer is p = 0.121
      [-0.0301, 0.8897, -0.0301, -0.0301, 0.1004, 0.7586, 0.9455, 0.6682, 1.128, 1.2853, -0.0301, -0.0301, -0.0301, 0.2193, 0.4637, -0.0301, -0.0301, 0.5001, 0.1825, -0.0301, 0.7894, 0.3257, -0.0301, 2.0616, 2.029, 0.4034, 0.4243, -0.0301, 1.3339, -0.0301]
      [-0.0301, -0.0301, -0.0301, 1.6777, -0.023, -0.0301, -0.0301, -0.0301, 1.1714, 0.5481, -0.0301, -0.0301, -0.0301, -0.0301, 0.7415, 0.2632, 0.4544, 0.7639, 0.4386, 0.6652, -0.0301, -0.0301, 1.9196, 1.8103, -0.0301, -0.0301, -0.0301, 1.742, -0.0301, 0.5524, -0.0301, -0.0301, 0.5082, -0.0301, -0.0301, -0.0301, 0.1918, 0.4871, 0.9921, -0.0301, ... 80 values]

  68,660 simulated data sets, 86 s
```

From top to bottom:

1. **The verdict.** Here: too many false alarms on ordinary data.
2. **What it thinks the function tests.** Check this line. If the guess is wrong, so is everything below it.
3. **Plain data.** The check most people do, and this test passes it.
4. **All kinds of data, on average.** Ties, skew, non-detects and unequal groups, mixed at random. This is where it fails.
5. **Each problem**, boiled down to its simplest cause, with a small data set you can check by hand.

## The verdicts

| Verdict | Meaning |
|---|---|
| **no problem found** | Nothing turned up in the kinds of data tried. This is not proof. |
| **FALSE ALARMS in particular cases** | Sound on average, but not in the case shown. Do your data look like it? |
| **FALSE ALARMS on everyday data** | Fine on ideal data, but not once ties, skew, non-detects and unequal groups come in. |
| **FALSE ALARMS even on ideal data** | Goes wrong even with bell-shaped, unrounded data. Close to a bug. |
| **BLIND** | Misses even an enormous effect. |
| **INCONSISTENT** | The answer changes when only the units or the order of the data change. |
| **OVERCAUTIOUS** | Safe, but it misses real effects more often than it needs to. |

"Too many" means more than 7.5% at the 5% level, or more than 2% at the 1% level. An excess smaller than that is not reported.

## If it guesses wrong

Name the kind of test yourself, as in `sc.crash_test(my_test, "paired")`:

| Name | Your function is called as | "Nothing to find" means |
|---|---|---|
| `"two-sample"` | `f(a, b)` | both groups come from the same population |
| `"k-sample"` | `f(a, b, c, ...)` | all groups come from the same population |
| `"paired"` | `f(a, b)` | within a pair, either value could have come first |
| `"association"` | `f(x, y)` | x and y are unrelated |
| `"centre"` | `f(x)` | the values are symmetric about zero |
| `"normality"` | `f(x)` | the values are normal |
| `"series"` | `f(x)`, in time order | nothing changes over time |
| `"table"` | `f([[a, b], [c, d]])` | the event is equally likely in both groups |

For anything else you can write your own `Design`. `audit/trend_and_tide.py` has an example.

## Other things you can do

| You want to | Use |
|---|---|
| judge a test only on data it claims to handle | `sc.crash_test(f, assumes=("normal",))` |
| check a claim to cope with autocorrelation | `sc.crash_test(f, "series", handles=("memory",))` |
| check a 95% interval instead of a p-value | `sc.crash_test(f, "population", interval=True, truth=sc.truth.median)` |
| add the check to your own test suite | `sc.assert_calibrated(f)` |
| get a corrected version of a faulty test | `fixed = sc.repair(f)` |
| check every test in a module | `sc.scan(module)` |

Or from the command line:

```bash
statcrash scipy.stats:ansari
statcrash mypackage.tests --scan --json results.json
```

`repair` works by shuffling, so it does not suit time series with memory or seasons, and it refuses tests of normality.

A test that takes seconds rather than milliseconds makes the search slow: at 3 seconds a call, a full search takes hours.
