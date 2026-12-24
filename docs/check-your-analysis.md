# Check your analysis

Use this when you have a table of data and an analysis that ends in a p-value.

**On this page:** [the idea](#the-idea) · [step by step](#step-by-step) · [read the report](#read-the-report) ·
[what to do next](#what-to-do-next) · [many tables](#many-tables-at-once) · [when it will not run](#when-it-will-not-run) · [options](#options)

## The idea

Suppose half your classes tried a new teaching method. statcrash shuffles which classes are labelled "new", so that any real effect is gone, and
runs your analysis again:

| Class | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Your table | new | new | new | usual | usual | usual |
| Shuffle 1 | usual | new | usual | new | new | usual |
| Shuffle 2 | new | usual | usual | new | usual | new |

It does this up to 2,000 times. Nothing is there to find, so your analysis should say "significant" about 5% of the time. If it does so 40%
of the time, a small p-value from your real table means little.

## Step by step

### 1. Write your analysis as a function

It takes the table and returns the p-value. Put *everything* inside: filtering, removing outliers, taking logs, choosing a test. Anything
you leave out is not checked.

```python
import pandas as pd
import scipy.stats as st
import statcrash as sc

table = pd.read_csv("examples/classes.csv")      # columns: classroom, method, score

def every_pupil(t):
    return st.ttest_ind(t.score[t.method == "new"], t.score[t.method == "usual"]).pvalue
```

This table is made up, and the new method does nothing. So a good analysis should find nothing.

Your table can stay as it is. The thing you measured can be:

- numbers, or numbers with limits such as `<0.01` and `>2400`
- yes and no, in any words
- categories, such as low, middle and high

Dates may be real dates or text. Your function gets every table back in the same form, so your code does not need to change.

Your function can also return a whole result: a SciPy result, an ANOVA table, or a fitted regression. statcrash then takes the p-value of
the column you are testing, and stops if it is not clear which one that is.

### 2. Say what you are testing: `no_effect`

This is the column to shuffle: the treatment, the group, the period, or the date if you are testing for a trend.

### 3. Say which rows belong together: `keep_together`

**This is the step that matters most.** Ask yourself: *if I took ten more rows here, would I have ten new pieces of evidence?*

Ten more pupils from the same class all tell you about the same teacher. They belong together. The same goes for patients from one clinic,
parts from one batch, repeated measurements of one person, or days in one year.

| You are testing | `no_effect` | `keep_together` |
|---|---|---|
| a treatment given to whole groups (classes, clinics, sites) | `"treatment"` | the group: `"clinic"` |
| two treatments that both occur in every group | `"treatment"` | the group: `"clinic"` |
| before against after | `"period"` | `"year"`, `"month"` or `"day"` |
| a trend over time | `"date"` | `"year"`, `"month"` or `"day"` |
| the link between two measurements | either one of them | the person, group or period they come from |

`"year"`, `"month"` and `"day"` work without a column of that name, as long as the table has one date column.

If every row really is separate evidence, leave `keep_together` out. If you leave it out by mistake, almost any analysis looks fine. So
statcrash then searches the table for rows that seem to belong together and tells you what it finds, but it cannot be certain.

### 4. Run it

Compare several versions of your analysis at once by giving each a name:

```python
def class_averages(t):
    return every_pupil(t.groupby("classroom").agg(score=("score", "mean"), method=("method", "first")))

report = sc.check_analysis(
    {"every pupil": every_pupil, "class averages": class_averages},
    table,
    no_effect="method",
    keep_together="classroom",
)
print(report)
```

## Read the report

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

WHAT THE COLUMNS MEAN
  False alarms: how often it reports p <= 0.05 when there is nothing to find. About 5% is right. In brackets:
    the range for tables like this one, because 16 blocks show only roughly how much one classroom differs
    from the next.
  Fair p-value: the share of shuffled copies that look at least as striking as your table.
  Notices 80% of the time: the smallest real change in score it would usually find, in rows where method is
    'usual'. Given for sound analyses only.

WHAT WAS DONE
  Shuffled method 2,000 times, in a table of 366 rows, and ran everything again each time.
  What moved: blocks with the same classroom (16: 8 'new', 8 'usual'); 12,870 arrangements.
  What was measured: score (worked out by trying). Time: 17 s.
```

The report starts with the answer and what to do about it. Then come the numbers behind it:

| Column | What it means |
|---|---|
| **Verdict** | See [the next section](#what-to-do-next). |
| **False alarms** | How often this analysis says "significant" when nothing is there. You want about 5%. The range in brackets is wide when you have few classes, because they show only roughly how much one class differs from the next. |
| **Its p-value** | What your analysis says now. |
| **Fair p-value** | The one to believe. It is the share of shuffled tables that looked at least as striking as yours. It stays fair even when the analysis is not sound, provided `keep_together` is right. |
| **Notices 80% of the time** | The smallest real change this analysis would usually find. Here, average scores would have to differ by about 8 points. Shown for sound analyses only. |

Look at "What moved" at the end as well. It should describe what you had in mind: here, 16 whole classes.

## What to do next

| Verdict | Meaning | What to do |
|---|---|---|
| **sound** | It keeps its promise on this table. | Use it. |
| **NOT SOUND** | It cries wolf too often. | Use an analysis marked "sound", or report the fair p-value. |
| **unclear** | It is sound only if your classes (or clinics, or years) hardly differ, and you have too few to show that. | Report the fair p-value, or try one value per class, such as the average. If you have more tables like this one, [check them together](#many-tables-at-once). |
| **not settled** | It looked sound, but rows that seem to belong together were shuffled one by one. | Run it again with the `keep_together` that the report suggests. |
| **NO ANSWER** | It failed on most shuffled tables. | The report gives the reason. |

To get the fair p-value directly, without the report:

```python
fair_analysis = sc.repair_analysis(every_pupil, no_effect="method", keep_together="classroom")
print(fair_analysis(table))
```

**"Neighbouring blocks resemble each other"** can appear when your table has dates. It means that one year looks like the next, so even whole
years are not quite separate evidence. The true rate of false alarms may then be higher than shown. Be careful with p-values close to 0.05.

### An example with dates

`examples/stream.csv` holds real measurements from one place over 16 years. Did they change after 2013?

```python
measured = pd.read_csv("examples/stream.csv")      # columns: date, value, period

def all_values(t):
    return st.mannwhitneyu(t.value[t.period == "after"], t.value[t.period == "before"]).pvalue

print(sc.check_analysis(all_values, measured, no_effect="period", keep_together="year"))
```

Leave out `keep_together="year"` to see the warning about rows that belong together.

## Many tables at once

Often you ask the same question many times: in every school, clinic, site or product. One small table can rarely show whether an analysis is
sound, but together they can. Add `by=` with the column that says which table a row belongs to:

```python
schools = pd.read_csv("examples/schools.csv")      # columns: school, classroom, method, score

many = sc.check_analysis(
    {"every pupil": every_pupil, "class averages": class_averages},
    schools,
    no_effect="method",
    keep_together="classroom",
    by="school",                   # analyse every school on its own
)
print(many)
```

```text
RESULT: 1 of 2 analyses is sound on these 20 tables: 'class averages'.

  Analysis         Verdict     False alarms          Its p <= 0.05   Fair p <= 0.05   Left, allowing for 20   Notices 80% of the time
  every pupil      NOT SOUND   25% (21% to 27%)      12 of 20        5 of 20          4                       -
  class averages   sound       4.4% (4.4% to 4.8%)   6 of 20         6 of 20          4                       a rise of 11.4 (0.93 SD)

WHAT TO DO
  - Use 'class averages'.
  - Do not rely on the p-values of 'every pupil'.
  - 6 of 20 tables have a fair p-value of 0.05 or less, where luck alone would give about 1. After allowing
    for the number of tables, 4 are left: school 3, school 1, school 2, school 5. Report those.
  - Choose one analysis and stay with it. Running both and reporting the smallest p-value gives 26% false
    alarms.

THE TABLES, with 'class averages' (the 12 with the smallest fair p-values)
  Table       Rows   Classrooms   Its p-value   Fair p-value   Allowing for 20
  school 3    141    14           0.001         0.002          0.020
  school 1    150    14           0.001         0.002          0.020
  school 2    129    13           0.00084       0.004          0.025
  school 5    142    14           0.001         0.005          0.025
  school 4    118    12           0.005         0.014          0.056
  school 19   147    14           0.046         0.049          0.163
  school 7    110    11           0.068         0.082          0.234
  school 9    138    14           0.126         0.130          0.325
  school 14   120    12           0.258         0.205          0.456
  school 13   110    11           0.183         0.240          0.480
  school 18   116    12           0.339         0.365          0.608
  school 10   148    14           0.358         0.395          0.608
  All 20 are in report.rows().
```

These scores are made up: the new method really adds 16 points in schools 1 to 5, and does nothing in the other 15. 'every pupil' gives a
p-value of 0.05 or less in 12 schools, and in 7 of those nothing happened. After allowing for 20 schools, four are left, and all four are real. School 4 is real too,
but it has too few classes to show it. (The report also explains its columns, as before.)

- **The verdict** is about the analysis, over all tables together.
- **The fair p-value** answers the question for each table. It holds whatever the verdict is.
- **Allowing for 20** matters because looking 20 times gives about one fair p-value below 0.05 by luck alone. Report the tables that are still at 0.05 or
  below in this column.

If your tables are in separate files, pass them as `{"name": table, ...}` and leave `by` out. `many.rows()` gives one line per table, ready
for `pd.DataFrame(many.rows())`, and `many.holds_up()` lists the tables that are left.

**`by` or `within`?** Use `by="school"` for one answer per school. Use `within="school"` for one answer from all schools together, while classes only
trade places inside their own school.

## When it will not run

| Message | Cause and cure |
|---|---|
| `which column is the outcome?` | Your analysis uses several columns. Name the measured one: `outcome="score"` |
| `the result holds several p-values` | Your function returns a table or model with more than one answer. Return the one you mean: `return model.pvalues["age"]` |
| `never changed the answer` | Your function does not use the shuffled column. It may work out the period from the date itself: then use `no_effect="date"`. Or it may use a table from outside the function instead of the one it is given. |
| `the dates could be day/month or month/day` | statcrash will not guess. Convert them: `table["date"] = pd.to_datetime(table["date"], dayfirst=True)` |
| `mostly numbers, but 'n/a' is not one` | Leave such cells empty, or drop those rows. |
| `column has missing values` | Drop those rows before you start. |

## Options

| Option | What it does |
|---|---|
| `outcome="value"` | Names the measured column. Worked out for you when there is only one candidate. |
| `by="school"` | Analyses every school on its own. See [many tables](#many-tables-at-once). |
| `within="region"` | Shuffles only inside each region. All regions are still one analysis. |
| `effect="multiply"` | How a planted change acts: `"multiply"` (a percentage), `"add"` (standard deviations) or `"flip"` (yes/no results). Chosen from the data if you leave it out. |
| `get=lambda r: r.p` | Picks the p-value out of what your function returns. |
| `runs=500` | Number of shuffles. The default is as many as fit in about a minute, from 100 to 2,000. With many tables, it is the number for each table. |
| `seconds=60` | Roughly how long it may take. It can take longer, because some shuffles are always needed. |
| `sensitivity=False` | Skips the "notices 80% of the time" part, which saves time. |

An analysis that takes 1 second needs 2 to 5 minutes on four cores.

The report is also an object: `report.ok`, `report.sound`, `report.best`, `report["every pupil"].rate`, and `report.to_dict()` for saving as JSON.
