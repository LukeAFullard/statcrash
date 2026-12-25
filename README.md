# statcrash

**statcrash checks whether your statistics cry wolf.**

A test that uses p <= 0.05 should give a false alarm about 5% of the time when there is nothing to find. Often the real figure
is 20% or 40%, and nothing in the output tells you. statcrash measures it.

## Which check do I need?

| Your question | Use | Guide |
|---|---|---|
| "I analysed my data. Can I trust the result?" | `check_analysis` | [Check your analysis](docs/check-your-analysis.md) |
| "I wrote, or want to use, a statistical test. Is it reliable?" | `crash_test` | [Check a test](docs/check-a-test.md) |

Do you work in R? [It checks R functions and models too](docs/use-from-r.md).

## Install

**Python** 3.10 or newer:

```bash
pip install "statcrash[examples] @ git+https://github.com/LukeAFullard/statcrash"
```

`[examples]` adds pandas and scipy, which the examples use. statcrash itself needs only numpy.

**R** 4.1 or newer. You do not need Python: it is fetched for you.

```r
install.packages("remotes")
remotes::install_github("LukeAFullard/statcrash", subdir = "r")
```

This repository is private for now, so both commands need access to it: `git` signed in to GitHub, and for R also a
[GitHub token](https://usethis.r-lib.org/articles/git-credentials.html).

It runs on Linux, Mac and Windows. To try the examples below, also download this repository, because they read files from its `examples` folder:

```bash
git clone https://github.com/LukeAFullard/statcrash
```

## Check your analysis

Did a new teaching method raise test scores? Eight classes used it and eight did not. We made this table up so that the method does
*nothing*. Run this from the `statcrash` folder. It takes less than half a minute.

```python
import pandas as pd
import scipy.stats as st
import statcrash as sc

table = pd.read_csv("examples/classes.csv")      # columns: classroom, method, score

def every_pupil(t):
    return st.ttest_ind(t.score[t.method == "new"], t.score[t.method == "usual"]).pvalue

def class_averages(t):
    return every_pupil(t.groupby("classroom").agg(score=("score", "mean"), method=("method", "first")))

print(sc.check_analysis(
    {"every pupil": every_pupil, "class averages": class_averages},
    table,
    no_effect="method",            # what you are testing
    keep_together="classroom",     # pupils in one class are not separate evidence
))
```

The report starts like this:

```text
RESULT: 1 of 2 analyses is sound on this table: 'class averages'.

  Analysis         Verdict     False alarms          Its p-value   Fair p-value   Notices 80% of the time
  every pupil      NOT SOUND   40% (21% to 47%)      0.005         0.231          -
  class averages   sound       4.9% (4.6% to 4.9%)   0.212         0.223          a rise of 7.99 (0.66 SD)

WHAT TO DO
  - Use 'class averages': p = 0.212.
  - Do not rely on the p-value of 'every pupil'.
  - Choose one analysis and stay with it. Running both and reporting the smallest p-value gives 40% false
    alarms.
```

The first analysis reports p = 0.005, which looks convincing. But on this table it cries wolf 40% of the time, because pupils in one
class share a teacher. Comparing class averages keeps the promised 5% and finds nothing, which is right.

Is 40% correct? Because the table is made up, we can check: in 1,500 new tables made the same way, the first analysis was fooled in 38%.

Your own table can stay as it is: numbers, yes/no, categories, values such as `<0.01` and dates written as text all work. You can also return a
whole result, such as a fitted regression. [The guide](docs/check-your-analysis.md) explains every line.

**Asking the same question in many schools, clinics or sites?** Add `by="school"`. You get one verdict on the analysis, a fair p-value for each school, and
the list of schools that still stand out after allowing for how many you looked at. [More](docs/check-your-analysis.md#many-tables-at-once)

## Check a test

```python
import scipy.stats as st
import statcrash as sc

print(sc.crash_test(st.cramervonmises_2samp))
```

statcrash makes up thousands of realistic data sets with nothing to find, and looks for the kinds that fool the test. It takes about a
minute. Here it finds a real fault in SciPy: false alarms when many values are tied. [The guide](docs/check-a-test.md) has the
full report.

## What it cannot do

- "No problem found" is not proof. It covers your table, or the kinds of data it tried.
- It cannot know which of your rows are separate evidence. It warns you, but you decide.
- It checks p-values. It does not check slopes, or trend labels such as "likely decreasing".

## More

- [How it works](docs/how-it-works.md)
- [The evidence that it works](docs/evidence.md): 0 of 262 sound analyses were accused, and 0 of 84 bad ones were called sound
- Folders: `src` is the Python package, `r` is the R package (after a change in `src`, run `python r/update.py`), `examples` holds the example data, `validation` and `audit` hold the scripts and results behind the evidence,
  `page` is the results page, and `drafts` holds an unposted report for SciPy

MIT licence.
