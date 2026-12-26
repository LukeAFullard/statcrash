# The evidence that it works

Every number on this page comes from a script in `validation/` or `audit/`.

## `check_analysis`

### It judges whole analyses correctly

`validation/whole_analysis.py` makes 100 tables from known recipes, half of them with a real effect, and
compares what `check_analysis` says about one table with what happens on 1,000 fresh ones. None of these tables was used while building it.

| | Analyses | Called sound | Called unclear | Accused |
|---|---|---|---|---|
| True false-alarm rate 12% or more | 56 | **0** | 28 | 28 |
| Sound (below 7.5%) | 158 | 113 | 44 | **1** |

- One sound analysis was accused: by luck, the blocks of that table looked very different. In 240 more sound cases this happened twice, so
  expect it about once in 100.
- The range it gives holds the true rate 82% of the time. The aim is 90%, so read it as a guide, not a guarantee.
- Changes it says are found 80% of the time were found 84% of the time, between 71% and 95% in most cases.
- Repaired analyses are sound, and find about as much as a test done block by block (`validation/repaired_power.py`).

### It also works for words, categories and values such as `<0.5`

`validation/words_and_limits.py` does the same with 75 more tables, in which results are written as yes and no, as three categories, or as numbers
with a limit.

| | Analyses | Called sound | Called unclear | Accused |
|---|---|---|---|---|
| True false-alarm rate 12% or more | 37 | **0** | 23 | 14 |
| Sound (below 7.5%) | 106 | 83 | 23 | **0** |

- The range holds the true rate 83% of the time.
- The fair p-value is fair: in 600 tables of each kind with nothing to find, it was 0.05 or less in 5.2%, 6.3% and 5.0%.
- Changes it says are found 80% of the time were found 83% of the time, between 65% and 98% in most cases.

### Many tables together give clearer answers

`validation/many_tables.py` makes 48 collections of 4, 12 or 40 small tables, 896 tables in all, and gives one verdict for each analysis of a collection.

| | Analyses | Called sound | Called unclear | Accused |
|---|---|---|---|---|
| True false-alarm rate 12% or more | 20 | **0** | 6 | 14 |
| Sound (below 6.5%) | 64 | 58 | 6 | **0** |

- **Fewer unclear answers.** "Unclear" was the verdict for 14% of these analyses. For single tables it was 34% in the first test above. When row-by-row analysis is right
  because blocks do not differ, one table alone rarely shows it: 189 of 240 such cases were unclear (`validation/sound_accused.py`).
- **Few false finds.** In 30 collections with no effect anywhere, no table was left after allowing for the number of tables. The p-values of the row-by-row
  analysis itself would have given 75 false finds in those 460 tables. With real effects in some tables, 2 of the 52 tables left by the sound analysis
  were false finds.
- **Real effects can be missed.** Of 103 tables with a real effect, about half were left. Small tables are weak, and allowing for many makes it harder.
- **The range is somewhat too narrow.** It holds the true rate 79% of the time, and 72% with 40 tables. The aim is 90%. None of the misses
  led to a wrong verdict in the table above.
- **Missed blocks are noticed.** With `keep_together` left out, it warned in 18 of 20 collections where that mattered and asked in the other 2.

### It matters on real records

166 USGS records from Missouri, Kansas and North Carolina, not used while building it. Did the second half of
the record differ from the first? (`audit/whole_analysis.py`)

| Analysis | False alarms, mean | Records with p <= 0.05 | Of those, fair p <= 0.05 |
|---|---|---|---|
| Mann-Whitney on all samples | **21%** | 90 | 63 |
| Outliers removed, logs, normality check, then a test | **21%** | 89 | 64 |
| Season removed, then Mann-Whitney | **22%** | 86 | 57 |
| Yearly medians, then Mann-Whitney | 4.2% | 60 | 58 |

When `keep_together="year"` was left out, all three row-by-row analyses looked sound (5.0%). The tool warned about years in 50 of the 55
records where Mann-Whitney's rate with whole years was 25% or more, in 9 of 42 where it was 15% to 25%, and asked about years in
all the others.

One record at a time, about two in three verdicts on the row-by-row analyses were "unclear". Checked together, all 166 records gave a clear answer
(`audit/many_records.py`): the three row-by-row analyses are not sound (20% to 21% false alarms), and yearly medians are (4.1%). With yearly medians,
39 records are left after allowing for 166. Many of these records cover the same years in the same region, so they are not fully separate
evidence. The check took 8 minutes on four cores.

### It tells suitable models from unsuitable ones in a well-known package

[statsmodels](https://www.statsmodels.org) is one of the main statistics packages for Python. Its models do what they should. But several fit the same data, and
nothing in the output says which one suits repeated measurements. `audit/statsmodels_models.py` checks models from its documentation on the data used there.

| Data and question | Model | False alarms | Verdict |
|---|---|---|---|
| Epilepsy trial, 59 patients with 4 visits: does the drug work? | Poisson regression, visits separate | **64%** | not sound |
| | GEE, [as documented](https://www.statsmodels.org/stable/gee.html) | 8.2% | unclear |
| | GEE with `cov_type="bias_reduced"` | 5.7% | unclear |
| | One total per patient | 4.6% | sound |
| 72 pigs weighed weekly: does copper change growth? | Mixed model, a level for each pig | **42%** | not sound |
| | The same with a growth rate for each pig (`re_formula="~Time"`) | 5.7% | sound |
| | One growth rate per pig | 5.3% | sound |

The [mixed-model page](https://www.statsmodels.org/stable/mixed_linear.html) models growth only. The question about copper was added here. The same Poisson regression
in R, on the same trial (`MASS::epil`), gives 63%.

## `check_interval`

### It judges intervals correctly

`validation/intervals.py` makes 900 tables from known recipes: differences, ratios, trends and yes/no results, most of them with a real effect. The check sees one table. Its
answer is compared with how often the interval contains the real effect in 1,000 fresh ones.

| The "95%" interval really contains the truth | Intervals | Called sound | Called unclear | Accused |
|---|---|---|---|---|
| Less than 85% of the time | 399 | **1** | 118 | 280 |
| 85% to 92.5% | 208 | 18 | 181 | 9 |
| 92.5% or more | 1553 | 1203 | 348 | **2** |

- **The share it reports is close to the truth**, typically within 1.6 percentage points. The range in brackets is somewhat too narrow: for the first two rows it holds the true
  share 83% of the time, where the aim is 90%.
- **It knew what every interval measures**: difference, ratio, slope per year or change in the share of yes.
- **Missed blocks are not always noticed.** With `keep_together` left out, it warned about 309 of the 399 bad intervals.

### The fair interval keeps its promise

The fair interval contained the real effect in 94.9% of these cases. The analyses' own intervals did so in 89.4%.

`validation/fair_intervals.py` tests this on 7,000 more tables, with values below a detection limit and with analyses that are bad on purpose. It does not search for
the two ends, but asks directly whether the real effect passes.

| Analysis | Its own interval contains the truth | The fair interval does |
|---|---|---|
| Rows compared, though rows in one block belong together (6 kinds) | 78% to 93% | 94% to 96% |
| One value per block (6 kinds) | 95% to 96% | 94% to 96% |
| Values below a limit replaced by half the limit, rows | 80% | 95% |
| The estimate shrunk to 60% | 53% | 94% |
| The estimate set to 0 when it is not significant | 76% | 94% |
| An interval that always has the same width | 72% | 94% |

### It matters on real records

`audit/interval_records.py` asks 42 USGS records how much ammonia or orthophosphate changed per year. In most of them many results are below a detection limit, and each analysis
puts half the limit in their place, which is a common habit. A trend of a known, realistic size was planted in shuffled copies.

| Analysis | Contains "no trend" when there is none | Contains a planted trend | Its estimate shows | Sound |
|---|---|---|---|---|
| Sen slope, all samples | 98% | **34%** | 53% of it | 2 of 42 |
| Sen slope, yearly medians | 98% | 81% | 73% | 28 of 42 |
| Line through logs, all samples | 87% | 71% | 80% | 2 of 42 |
| Line through logs, yearly medians | 95% | 93% | 90% | **39 of 42** |

A check with nothing to find would have passed the Sen slope. Only a planted trend shows that it hides about half of a real change. The Sen slope itself is not to blame: in the six
records with few results below a limit, it shows planted trends in full. For logarithms the size of the effect can be worked out: with 60% of results below the
limit, about two thirds of a trend is left. In the ten records with that many or more, the check found 63% for all samples.

## `check_claim`

### It judges made-up claims correctly

`validation/claims.py` makes up series for which the truth is known, writes a claim about each in words, and checks it.

- **The number.** All 1,568 right numbers were called right, and all 572 wrong ones were called wrong. `validation/more_claims.py` does the same for rates per year, months,
  quarters, the year to a month, the biggest and the first change, runs and levels, in many wordings. All 2,501 right claims were called right. Of 3,720 wrong ones, 3,715 were called
  wrong, and five that missed by less than rounding were called nearly right.
- **Chance movements.** In 2,258 series nothing lasting happens. "It is more than ordinary ups and downs" was said about 1% of them, or 3% when the start was the one that
  gives the largest change. The worst kind of series, one that wanders freely, gave 5% and 8%.
- **Real rises.** A rise of six times the error of a single year was recognised in 99% of series of 60 years or more. With 15 to 30 years that was 64%, and most of the others
  were called "perhaps". A rise of three times the error is seldom recognised.
- **Pauses.** When a rise only seemed to stop, it was called a real stop in 5 of 89 cases. When it had really stopped, that was recognised in about 7 of 10 cases after 20 years, and in
  fewer than half after 10 years.

### It gives sensible answers about real series

`audit/public_claims.py` checks 20 claims of a well-known kind about sea ice, temperature, carbon dioxide and unemployment. We wrote them ourselves; they are not quotes.
[All answers](../audit/public_claims.txt)

| Claim | What it found |
|---|---|
| Arctic sea ice is up more than 30% since 2012 | Right, but from the average of 2010 to 2014 it is up 2.6% |
| Arctic sea ice has fallen by a third since 1979 | Right, and more than ordinary ups and downs |
| There has been no warming since 1998 (said in 2012) | Nearly right, but the years next to 1998 give a different answer |
| Arctic sea ice has halved since 1980 | Not right: down 37% |

### It can tell a picked region from one that changed

`validation/picked_groups.py` makes up tables with 5 to 50 regions of very different size, and claims about one of them.

- **Nothing special happened.** The claim is about the region with the largest rise, or about the region and the start year with the largest change of all. It was wrongly said to stand out in 11 of 729 cases (1.5%).
- **One region really changed.** With a change of 8 times the error, it was said to stand out in 62% of cases, and "perhaps" in 19%. With 4 times the error, that was 28% and 16%. The error here is the usual difference between
  two years without any change.
- **It depends on the kind of ups and downs.** Where regions jump about from year to year, 93% of the large changes were found. Where they wander freely, it was 13%, because regions
  then drift far apart without any cause.

`audit/public_groups.py` uses the household income and the unemployment of all US states. [All answers](../audit/public_groups.txt)

| Claim | What it found |
|---|---|
| Income in Maine is up 42% since 2015 | Right, and the largest rise of all. But one of 51 states strays this far in 41% of made-up tables |
| Income in Ohio is up 21% since 2015 | Right, but the average of all states went up 18% |
| Unemployment in Nevada more than tripled between 2019 and 2020 | Right, and Nevada stands out |

It also took the states with the largest rise and the largest fall for every start year from 1990 to 2020. None of these 124 was said to stand out.

### It refuses many long sentences, and misreads few

We took 551 sentences with statistics from news sites in Britain, Ireland, Australia, New Zealand, Canada, the United States, Germany and Qatar. We first marked by hand which of them hold one claim that a table
could settle, and only then ran the reader, which had not seen them. The sentences came in two sets, and the reader was improved between the two.

| Sentences with one claim | First version | Now |
|---|---|---|
| Read correctly | 20 of 120 | 41 of 120 |
| Misread | 16 | 7 |
| Refused | 84 | 72 |

The other 431 sentences hold several claims, a forecast, a comparison between places, or no claim. The first version read 42 of them as if they were a claim, and the new one 22.

The causes of these misreadings have been corrected since, but others will turn up, so look at the line "Read as" in every report. News sentences are long. A claim that you shorten yourself is
read far more often. This trial is not in the repository, because the sentences belong to the news sites.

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
