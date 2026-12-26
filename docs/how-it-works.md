# How it works

You do not need this page to use statcrash. It is for readers who want to know what happens inside.

## `check_analysis`

A *block* is a set of rows that stay together: a class, a clinic, a year.

1. **Take out the real effect.** If your table holds a real change, shuffling would turn it into extra differences between blocks, and a sound
   analysis would be blamed for them. So the change is removed first. That also removes a little of the ordinary difference between blocks, which is put
   back. The fair p-value uses your table as it is.
2. **Shuffle whole blocks and rerun.** The share of runs with p <= 0.05 is the false-alarm rate.
3. **Allow for having few blocks.** Sixteen classes show only roughly how much classes differ. statcrash works out the smallest and largest difference
   your table still allows, makes tables with each, and reruns the analysis on them. That gives the range in brackets. An analysis is called sound only if it holds
   up at both ends, and is accused only if it fails at both.
4. **Look for missed blocks.** Every other column, and the years, months and days of the date, are searched for rows that resemble each
   other more than chance allows. If keeping them together raises the false-alarm rate, you get a warning. The smallest blocks come first: visits belong to
   a patient before patients belong to a clinic. A column such as age, which only looks important because it is the same at every visit of a patient,
   is left out.
5. **Plant known changes.** Changes of different sizes are added to shuffled tables to find the smallest one that is noticed 80% of the time.
   A value such as `<0.5` stays there until the change lifts it above the limit.

### Many tables

With `by=`, steps 1 and 2 are done in every table, and the results are put together:

1. **One rate.** The false-alarm rate is the average over all tables.
2. **One range.** A single small table hardly shows how much its blocks differ. So one amount is sought that fits all tables together, measured against the
   ordinary differences between rows. One table with wildly different blocks cannot decide for the rest. If an analysis is sound overall but goes wrong in
   such a table, the report names that table.
3. **A fair p-value for each table.** Every table gets 199 shuffles. Those that are still close to the line get more.
4. **Allowing for the number of tables.** The fair p-values are adjusted by the method of Benjamini and Hochberg.

### Its limits

- **It is only as good as `keep_together`.** Shuffling assumes that whole blocks could have traded places if nothing had changed. If neighbouring
  years resemble each other, that is not quite true. It warns, but cannot correct for it.
- **Few blocks say little.** With 10 to 25 blocks and mild differences between them, "unclear" is often the only honest answer. Many tables
  like it, checked together, usually settle it.
- **A sound analysis is accused now and then.** That can happen when the blocks of one table look very different by luck: about 1 in 100 in our tests.
- **Many tables are treated as separate evidence.** If they share something, such as the same dry year at every site, the range for all tables together is
  too narrow. The fair p-value of each table is not affected.
- **A fair p-value has a floor.** Eight classes can be split in half in only 70 ways, so the fair p-value cannot go below about 0.03, however large the effect.
  Such a table cannot be left after allowing for 40 tables. The report names these tables.
- **Yes/no results and categories with a large real effect are harder.** When most answers have become "yes", less can be seen of how much
  blocks differ, so the rate can read too low.

## `check_interval`

It shuffles in the same way as `check_analysis`, with the same range for few blocks and the same search for missed blocks. The rest is new:

1. **What does the interval measure?** Changes of several sizes are planted in shuffled copies: a number is added, or everything is multiplied, or for yes/no
   results the share of yes is raised. The right scale is the one on which the interval follows in proportion. A slope of 0.4 per year and one of 0.0011
   per day are told apart by their size.
2. **Does it contain the truth?** With nothing to find, the truth is "no change". If the interval moves along exactly with every planted change, the answer is the same
   for a change of any size. Otherwise four changes are planted as well, a small and a large one in both directions, and the worst result counts. For numbers the large one
   is 1.5 standard deviations, or what your analysis found if that is more. That is how it finds an analysis that flattens changes.
3. **The fair interval.** Is a rise of 5 possible? Take 5 out of the "new" group, shuffle, and put 5 back. If 5 is the truth, your table is just one of these
   tables. So your interval should miss 5 by no more, compared with its width, than theirs do in 95% of cases. All changes that pass form the fair interval, and
   its two ends are found by trying. This is an old idea, known as inverting a permutation test. Here the measure of surprise is your own
   interval, so it works for any analysis. If your analysis flattens changes, the distance is measured from what it usually reports for a change of 5.

### Its limits

- **It is only as good as `keep_together`**, as above.
- **The change is taken to be the same for all rows of a group.** If it differs between blocks, the fair interval is about the average, and is a guide.
- **Yes/no results are harder.** A change can only be planted by switching some answers by chance, so the fair interval is not exact.
- **It is not the only interval that could be right.** A sound analysis that uses the data well can give a narrower one.

## `check_claim`

1. **Read the sentence.** Dates, amounts and words such as "rose" or "highest" are taken out one by one. An amount counts only if it stands next to its word. If a number is
   left over, or two readings are possible, it stops and says why. If only one part of a long sentence can be read, the rest is left out, but only when it holds no number,
   date, record, condition or forecast. No language model is used, so the same sentence always gives the same answer.
2. **Check the number**, allowing for rounding. If it is wrong, the usual slips are tried: percentage points for percent, the wrong base, "to 300%" for "by 300%", other start years,
   and for tables with months also January to December and similar. If the sentence leaves something open, such as what June is compared with, the usual readings are tried and the
   report names them. A second way to read the *table* is only mentioned, and never counts as right.
3. **Look at the start.** The start year is compared with the two years on each side. If 80% or more of the change disappears when you start from those
   years, the report says that the start decides it. If more than 40% disappears, it says "partly".
4. **Make up series in which nothing lasting happens.** Public series differ: some return to their usual level, some wander off, and some do a bit of both. So series of 14 kinds
   are made, with the same surprises as in your table. Those that resemble your table count most: in how much one step looks like the step before, and in how far the values stray
   from a straight line. A steady rise changes neither, so a real rise does not hide itself. Then it counts how often the made-up series show such a change between two years,
   such a steep line through all years, and such a line when the start is picked to suit the claim. For records, first rises and runs, it counts how often the last year of a
   made-up series is one.
5. **For "has not risen since"**, the earlier rise is added to the made-up series. If they show such a pause often, the pause is no sign that the rise stopped.
6. **For one region out of many** (`by=`), whole tables are made up. First every region is compared with the average of the others, so what happens everywhere drops out. Then tables are made in which
   each region has ups and downs like its own, but none moves away from the others for good. In every table, the region that strays furthest for its own ups and downs is noted. The answer is how often that
   one strays as far as the region in the claim. What kind of ups and downs a region has is learned from the region itself and from all the others, because the regions of one table are often alike.
   For records, first rises and runs it is simpler: the chance for one region, times the number of regions.

The idea of trying other start and end years to find picked ones is not new. Asudeh and others described it in
[On Detecting Cherry-picked Trendlines](https://doi.org/10.14778/3380750.3380762) (2020).

### Its limits

- **The chance is an average over kinds of series.** If yours truly wanders, false alarms are more common than on average: 5% to 8% in our tests.
- **It sees only what is in your table.** With `by=` it can tell that one region out of 50 may have been picked. It cannot know that somebody also chose between 20 kinds of crime.
- **One wild year** in a region, such as 2020 for unemployment, makes that region look restless. Then a real change is less likely to stand out.
- **The surprises are taken to be alike in all years.** A change in how things are counted is not noticed.

## `crash_test`

1. **Hunt.** A search that learns as it goes over sample sizes, shapes, rounding, nondetects and so on spends its simulations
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

It works out what your function tests from how it behaves. Does the answer change when pairs are broken up, when the order is shuffled, when a constant is
added? Unusual tests can fool it: a unit-root test, for example, rejects "nothing changes over time" for good reason.

## Related work

[Hypothesis](https://hypothesis.readthedocs.io) searches for inputs that break a rule, but a false-alarm rate is not a
property of any single input. [imprint](https://arxiv.org/abs/2212.10042) proves bounds on the error rate over a grid
of parameters that you define. Metamorphic testing has been applied to
[regression software](https://arxiv.org/abs/2108.07584). A short literature search found no tool that combines a hunt
over data conditions with guaranteed confirmation, but it was a search, not a review.
