# Check an interval

Use this when your analysis ends in an interval, such as "a rise of 3 points, 95% interval 1 to 5".

**On this page:** [the idea](#the-idea) · [step by step](#step-by-step) · [read the report](#read-the-report) ·
[what to do next](#what-to-do-next) · [what the interval measures](#what-the-interval-measures) · [when it will not run](#when-it-will-not-run) ·
[options](#options)

## The idea

A 95% interval makes a promise: in 95 of 100 studies like yours, it contains the true value. You cannot see whether yours keeps that promise, because
you do not know the true value.

statcrash makes tables where it *is* known. It shuffles your own table so that nothing is left to find, adds a change of a known size, and runs your
analysis. It does this up to 2,000 times and counts how often the interval contains the change that was added.

If a "95%" interval does so only 60% of the time, it is too narrow, and the real uncertainty is larger than you would report.

## Step by step

This is the same made-up table as in [Check your analysis](check-your-analysis.md): 16 classes, of which eight tried a new teaching method that does
*nothing*. The function now returns an interval in place of a p-value.

```python
import pandas as pd
import scipy.stats as st
import statcrash as sc

table = pd.read_csv("examples/classes.csv")      # columns: classroom, method, score

def every_pupil(t):
    test = st.ttest_ind(t.score[t.method == "new"], t.score[t.method == "usual"])
    return test.confidence_interval()

def class_averages(t):
    return every_pupil(t.groupby("classroom").agg(score=("score", "mean"), method=("method", "first")))

print(sc.check_interval(
    {"every pupil": every_pupil, "class averages": class_averages},
    table,
    no_effect="method",            # the change is between these groups
    keep_together="classroom",     # pupils in one class are not separate evidence
))
```

`no_effect` and `keep_together` mean the same as for a p-value. The second one matters most:
[how to choose it](check-your-analysis.md#3-say-which-rows-belong-together-keep_together).

Your function can return:

- the two ends, `(low, high)`, or `(estimate, low, high)`;
- a dictionary or named tuple with names such as `low` and `high`, or `ci_lower` and `ci_upper`;
- a SciPy result, such as a t-test, `theilslopes` or `bootstrap`;
- a fitted statsmodels model, or its table of intervals. The row of the column in `no_effect` is picked out.

If more than one interval could be meant, it stops and asks you to return the right one.

## Read the report

```text
RESULT: 1 of 2 intervals is sound on this table: 'class averages'.

  Analysis         Verdict     Contains the truth   Its interval   Fair interval
  every pupil      NOT SOUND   60% (52% to 78%)     1.08 to 6.00   -2.4 to 8.7
  class averages   sound       95% (95% to 95%)     -2.0 to 8.3    -2.0 to 8.0

WHAT TO DO
  - Use 'class averages': -2.0 to 8.3.
  - Do not rely on 'every pupil'. It is too narrow: it should be about 2.3 times as wide. Its fair interval
    would be -2.4 to 8.7.
```

The first analysis says that scores rose by 1 to 6 points. That looks like a real effect, but such an interval contains the truth only 60% of the time.
The second one says anything from a fall of 2 to a rise of 8. That is less exciting, and right.

| Column | What it means |
|---|---|
| **Verdict** | See [the next section](#what-to-do-next). |
| **Contains the truth** | How often the interval contains the change that was added. You want about 95%. The range in brackets is wide when you have few classes, because they show only roughly how much one class differs from the next. |
| **Its interval** | What your analysis says now. |
| **Fair interval** | All changes that shuffling cannot rule out. It keeps its promise even when the analysis does not, provided `keep_together` is right. |

## What to do next

| Verdict | Meaning | What to do |
|---|---|---|
| **sound** | It keeps its promise on this table. | Use it. |
| **NOT SOUND** | It misses the truth too often. | Use an analysis marked "sound", or report the fair interval. |
| **unclear** | It is sound only if your classes (or clinics, or years) hardly differ, and you have too few to show that. | Report the fair interval, or try one value per class, such as the average. |
| **not settled** | It looked sound, but rows that seem to belong together were shuffled one by one. | Run it again with the `keep_together` that the report suggests. |
| **NO ANSWER** | It failed on most shuffled tables. | The report gives the reason. |

Two other things it can tell you:

- **"Its estimate shows only 80% of that."** The analysis makes real changes look smaller than they are. This happens, for example, when results
  below a detection limit are replaced by half the limit. The fair interval allows for it.
- **"The interval is wider than it needs to be."** It is safe, but your table could tell you more. A common cause is ignoring that the same people, sites
  or machines were measured before and after.

## What the interval measures

An interval can be about a difference, a ratio, a percentage or a slope. statcrash works this out by adding changes and watching how
your interval moves, and prints what it found under "What was done":

```text
  What the interval measures: difference in score, method 'new' against method 'usual' (worked out by trying).
```

Check that line. If it is wrong, or the report says it could not tell, say it yourself:

| `measures=` | Example |
|---|---|
| `"difference"` | 3 points higher, or 0.4 per year. **A slope is a difference.** |
| `"ratio"` | 1.2 times as much |
| `"percent"` | 20% more |
| `"fraction"` | 0.2 more, meaning 20% |
| `"log ratio"` | a difference between logarithms |
| `"percentage points"` | 12 points more patients recover. For yes/no results |
| `"odds ratio"`, `"log odds ratio"` | from a logistic regression. For yes/no results |

For anything else, such as a correlation, statcrash checks only whether the interval contains "no effect" when there is none. You then get no fair interval.

## When it will not run

| Message | Cause and cure |
|---|---|
| `gives no interval` | Your function returns something else, such as a p-value. Return `(low, high)`. |
| `the result holds several intervals` | Return the one you mean, for example `tuple(model.conf_int().loc["age"])`. |
| `does not look like an interval for the effect of` | The interval may be about the average of one group. Return the interval of the *difference* between groups. |
| `takes one table at a time` | `by=` works for p-values only, so far. Check a few of your tables separately. |

[More messages](check-your-analysis.md#when-it-will-not-run) that both checks have in common.

## Good to know

- **One change for everybody.** The fair interval assumes that the change is the same for all rows of a group. If a treatment helps some
  clinics much more than others, read it as a guide.
- **Very few blocks give no fair interval.** Three clinics against three can be shuffled in only 20 ways, too few to rule anything out, so the column stays empty.
  Four against four is enough, but expect a wide interval.
- **Choose one analysis.** Do not pick the interval you like best.

## Options

| Option | What it does |
|---|---|
| `level=0.95` | What your interval promises. For a 90% interval use `level=0.9`. |
| `measures="difference"` | What the interval is about. See [above](#what-the-interval-measures). |
| `outcome="score"` | Names the measured column. Worked out for you when there is only one candidate. |
| `within="region"` | Shuffles only inside each region. |
| `get=lambda r: r.ci` | Picks the interval out of what your function returns. |
| `runs=1000` | Number of shuffles. The default is as many as fit in about a minute, from 400 to 2,000. |
| `seconds=60` | Roughly how long it may take. It can take longer, because some shuffles are always needed. |

The report is also an object: `report.ok`, `report.sound`, `report.best`, `report["every pupil"].contains`, `report["every pupil"].fair`, and
`report.to_dict()` for saving as JSON.
