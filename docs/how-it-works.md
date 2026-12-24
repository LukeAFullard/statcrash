# How it works

You do not need this page to use statcrash. It is for readers who want to know what happens inside.

## `check_analysis`

A *block* is a set of rows that stay together: a class, a clinic, a year.

1. **Take out the real effect.** If your table holds a real change, shuffling would turn it into extra differences between blocks, and a sound
   analysis would be blamed for them. So the change is removed first. The fair p-value uses your table as it is.
2. **Shuffle whole blocks and rerun.** The share of runs with p <= 0.05 is the false-alarm rate.
3. **Allow for having few blocks.** Sixteen classes show only roughly how much classes differ. statcrash works out the smallest and largest difference
   your table still allows, makes tables with each, and reruns the analysis on them. That gives the range in brackets. An analysis is called sound only if it holds
   up at both ends, and is accused only if it fails at both.
4. **Look for missed blocks.** Every other column, and the years, months and days of the date, are searched for rows that resemble each
   other more than chance allows. If keeping them together raises the false-alarm rate, you get a warning.
5. **Plant known changes.** Changes of different sizes are added to shuffled tables to find the smallest one that is noticed 80% of the time.
   Values at a detection limit stay there.

### Its limits

- **It is only as good as `keep_together`.** Shuffling assumes that whole blocks could have traded places if nothing had changed. If neighbouring
  years resemble each other, that is not quite true. It warns, but cannot correct for it.
- **Few blocks say little.** With 10 to 25 blocks and mild differences between them, "unclear" is often the only honest answer.
- **Yes/no results and categories with a large real effect are harder.** When most answers have become "yes", less can be seen of how much
  blocks differ, so the rate can read too low.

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
