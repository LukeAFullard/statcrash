# statcrash

**statcrash checks whether your statistics cry wolf.**

A test that uses p <= 0.05 should give a false alarm about 5% of the time when there is nothing to find. Often the real figure
is 20% or 40%, and nothing in the output tells you. statcrash measures it.

## Which check do I need?

| Your question | Use | Guide |
|---|---|---|
| "I analysed my data. Can I trust the result?" | `check_analysis` | [Check your analysis](https://github.com/LukeAFullard/statcrash/blob/main/docs/check-your-analysis.md) |
| "I report an interval, such as *a rise of 3, 95% interval 1 to 5*. Is it wide enough?" | `check_interval` | [Check an interval](https://github.com/LukeAFullard/statcrash/blob/main/docs/check-an-interval.md) |
| "I wrote, or want to use, a statistical test. Is it reliable?" | `crash_test` | [Check a test](https://github.com/LukeAFullard/statcrash/blob/main/docs/check-a-test.md) |
| "Somebody says *up 30% since 2012*. Is that right, and is it fair?" | `check_claim`, `check_article` | [Check a claim](https://github.com/LukeAFullard/statcrash/blob/main/docs/check-a-claim.md) |

Do you work in R? [It checks R functions and models too](https://github.com/LukeAFullard/statcrash/blob/main/docs/use-from-r.md).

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
whole result, such as a fitted regression. [The guide](https://github.com/LukeAFullard/statcrash/blob/main/docs/check-your-analysis.md) explains every line.

**Asking the same question in many schools, clinics or sites?** Add `by="school"`. You get one verdict on the analysis, a fair p-value for each school, and
the list of schools that still stand out after allowing for how many you looked at. [More](https://github.com/LukeAFullard/statcrash/blob/main/docs/check-your-analysis.md#many-tables-at-once)

## Check an interval

A 95% interval promises to contain the true value 95% of the time. Let your function return the interval in place of the p-value:

```python
def every_pupil(t):
    return st.ttest_ind(t.score[t.method == "new"], t.score[t.method == "usual"]).confidence_interval()

print(sc.check_interval(
    {"every pupil": every_pupil, "class averages": class_averages},
    table,
    no_effect="method",
    keep_together="classroom",
))
```

```text
RESULT: 1 of 2 intervals is sound on this table: 'class averages'.

  Analysis         Verdict     Contains the truth   Its interval   Fair interval
  every pupil      NOT SOUND   60% (52% to 78%)     1.08 to 6.00   -2.4 to 8.7
  class averages   sound       95% (95% to 95%)     -2.0 to 8.3    -2.0 to 8.0
```

statcrash added known changes to shuffled copies of the table. The first "95%" interval contained the change only 60% of the time. The *fair interval*
keeps the promise even when the analysis does not. It works for differences, ratios, percentages, slopes and odds ratios. [The guide](https://github.com/LukeAFullard/statcrash/blob/main/docs/check-an-interval.md)
has the full report.

## Check a test

```python
import scipy.stats as st
import statcrash as sc

print(sc.crash_test(st.cramervonmises_2samp))
```

statcrash makes up thousands of realistic data sets with nothing to find, and looks for the kinds that fool the test. It takes about a
minute. Here it finds a real fault in SciPy: false alarms when many values are tied. [The guide](https://github.com/LukeAFullard/statcrash/blob/main/docs/check-a-test.md) has the
full report.

## Check a claim

Statistics are quoted in the news, on TV and in politics to support a point. Give statcrash the claim, in plain English, and the public numbers that it comes from:

```python
import pandas as pd
import statcrash as sc

ice = pd.read_csv("examples/sea_ice.csv")        # columns: year, extent

report = sc.check_claim("Arctic sea ice is up more than 30% since 2012", ice)
print(report)
```

```text
RESULT: The number is right, but it depends on the start: counted from the average of 2010 to 2014, it is up
        2.6%, and ordinary ups and downs give this easily.
```

`report.save("claim.html")` puts the result in a page with a chart that you can send to someone:

![The chart of this claim. The ice shrank from 7 to below 5 since 1979. 2012 is the lowest year of all, and the claim starts there.](https://raw.githubusercontent.com/LukeAFullard/statcrash/main/docs/images/sea-ice.svg)

If the claim is about one region, school or product of many, add `by="region"`. The report then says whether that one stands out, or whether you would find one like it anyway among so many.

The full report shows the working: the numbers behind the claim, the same change from other start years, how often ordinary ups and downs give such a change, and a fair way
to say it. To check several claims from one article at once, use `check_article` ([more](https://github.com/LukeAFullard/statcrash/blob/main/docs/check-a-claim.md#several-claims-at-once)). [The guide](https://github.com/LukeAFullard/statcrash/blob/main/docs/check-a-claim.md) explains every part.

## What it cannot do

- "No problem found" is not proof. It covers your table, or the kinds of data it tried.
- It cannot know which of your rows are separate evidence. It warns you, but you decide.
- It checks p-values, intervals and claims about numbers over time. It does not check labels such as "likely decreasing", or predictions.
- It checks a claim against the table you give it. It cannot tell whether that is the right table.

## More

- [How it works](https://github.com/LukeAFullard/statcrash/blob/main/docs/how-it-works.md)
- [The evidence that it works](https://github.com/LukeAFullard/statcrash/blob/main/docs/evidence.md). For p-values, 1 of 328 sound analyses was accused, and 0 of 113 bad ones were called sound. For intervals, that was 2 of 1,553
  and 1 of 399. For claims, 8,356 of 8,361 made-up ones were judged correctly, and 1% to 3% of chance movements were taken for a real change. A region that was only picked was said to stand out in 11 of 729 cases
- Folders: `src` is the Python package, `r` is the R package (after a change in `src`, run `python r/update.py`), `examples` holds the example data, `validation` and `audit` hold the scripts and results behind the evidence,
  `page` is the results page, and `drafts` holds an unposted report for SciPy and ideas for later

MIT licence.
