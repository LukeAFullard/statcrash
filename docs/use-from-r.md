# Use it from R

Your analysis stays an ordinary R function. The work is done in Python, but you do not need to know or install it.

## Install

```r
install.packages("remotes")
remotes::install_github("LukeAFullard/statcrash", subdir = "r")
```

If you have downloaded the repository, this does the same: `remotes::install_local("statcrash/r")`.

The first check fetches Python with numpy and pandas. That takes a minute or less, needs the internet, and happens once. It is kept apart from any Python
you already have.

## Check your analysis

```r
library(statcrash)

pupils <- read.csv(system.file("extdata", "classes.csv", package = "statcrash"))    # classroom, method, score

every_pupil <- function(d) t.test(score ~ method, data = d)

class_averages <- function(d) {
  t.test(score ~ method, data = aggregate(score ~ classroom + method, d, mean))
}

check_analysis(
  list("every pupil" = every_pupil, "class averages" = class_averages),
  pupils,
  no_effect = "method",
  keep_together = "classroom"
)
```

```text
RESULT: 1 of 2 analyses is sound on this table: 'class averages'.

  Analysis         Verdict     False alarms          Its p-value   Fair p-value   Notices 80% of the time
  every pupil      NOT SOUND   40% (21% to 47%)      0.005         0.233          -
  class averages   sound       4.8% (4.4% to 4.8%)   0.218         0.227          a rise of 8.08 (0.67 SD)

WHAT TO DO
  - Use 'class averages': p = 0.218.
  - Do not rely on the p-value of 'every pupil'.
  - Choose one analysis and stay with it. Running both and reporting the smallest p-value gives 40% false
    alarms.
```

The report and all options are the same as in Python, so [the guide](check-your-analysis.md) applies. `?check_analysis` lists the options. Options are written the R way: `by = "school"`,
`runs = 500`, `sensitivity = FALSE`.

Your function may return:

- a test, such as `t.test()`, `wilcox.test()` or `fisher.test()`;
- a fitted model: `lm`, `glm`, `aov`, `lme`, or `lmer` with the package lmerTest loaded. The p-value of the column in `no_effect` is picked out;
- a comparison of two models with `anova()`;
- a p-value.

If more than one p-value could be meant, it stops and asks you to return the right one.

With many tables, `tables(report)` gives a data frame with one line for each.

## Check an interval

`t.test()` gives an interval too, so the same two functions will do:

```r
check_interval(
  list("every pupil" = every_pupil, "class averages" = class_averages),
  pupils,
  no_effect = "method",
  keep_together = "classroom"
)
```

[Check an interval](check-an-interval.md) explains the report. Your function may return:

- a test that holds an interval, such as `t.test()`, or `wilcox.test(..., conf.int = TRUE)`;
- a fitted model: `lm`, `glm`, `lme` or `lmer`. The interval is then the estimate plus and minus a multiple of its standard error;
- the result of `confint(model)`, if that is what you report;
- `c(low, high)` or `c(estimate, low, high)`.

`interval(result, "method", pupils)` shows which interval is picked out.

## Check a claim

```r
ice <- read.csv(system.file("extdata", "sea_ice.csv", package = "statcrash"))
check_claim("Arctic sea ice is up more than 30% since 2012", ice)
```

If the claim is about one region of many, name the column with the regions:

```r
states <- read.csv(system.file("extdata", "state_income.csv", package = "statcrash"))
check_claim("Household income in Maine is up 42% since 2015", states, by = "state")
```

To see it in a chart, write the report to a file and open it in a browser:

```r
report <- check_claim("Arctic sea ice is up more than 30% since 2012", ice)
report$save("sea-ice.html")   # the chart and the whole report
report$save("sea-ice.svg")    # only the chart
```

[Check a claim](check-a-claim.md) explains the report. The series can be a data frame, a yearly, quarterly or monthly `ts` such as `AirPassengers`, or a vector with years as names.

To check several claims from one article at once:

```r
deaths <- read.csv(system.file("extdata", "nz_road_deaths.csv", package = "statcrash"))
check_article(
  list(
    "Road deaths rose by 15% in 2026",
    "Road deaths are up 15% since 2025",
    list(claim = "Over 60% of fatal crashes involved speed", data = NULL, why = "needs the table of causes")
  ),
  deaths,
  source = list(name = "Ministry of Transport", provisional = c(2025, 2026)),
  title = "NZ road deaths in 2026"
)
```

## Check a test

```r
crash_test(function(x, y) wilcox.test(x, y, exact = FALSE), "two-sample")
```

[Check a test](check-a-test.md) explains the result.

## Good to know

- **Use the arguments of your function.** Work with `d`, not with the table outside the function, or shuffling has no effect.
- **Factors, their order, dates and missing values** arrive in your function as they were in your table.
- **Your own Python.** To use it, call `reticulate::use_python()` before the first check. It needs numpy and pandas.
- **RStudio and Windows use one processor core.** Elsewhere it uses up to eight. In RStudio you can still get them all by running your script
  with `Rscript`.
- **Random numbers.** If your analysis uses them, the same `seed =` still gives the same report. Your own random numbers go on as if nothing had happened.
