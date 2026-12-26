# Ideas for later

Nothing here is promised, and most of it is not built.

## Check statistics quoted in the media, on TV and in politics

*The question:* statistics are quoted as evidence for decisions. Could a tool test them, judge how accurate they are, and catch misleading ones?

A quoted number can go wrong in three ways, and each needs a different check.

| What can be wrong | How to check it | How much a program can do |
|---|---|---|
| **The number itself**: wrong, out of date, or not what the source says | Find the source and compare | Needs the source. Often the honest answer is "cannot be checked" |
| **The arithmetic**: impossible for that sample size, a poll lead inside its margin of error, "doubled" from 1 to 2 cases, a relative risk without the absolute one | Rules that need only the quoted numbers | Nearly all of it |
| **The choice**: a convenient start year, one group of many, one bad month called a trend | Take the full public series and try all the other choices that could have been made | Nearly all of it, once the series is there. **This is where statcrash fits** |

The third is the promising one. statcrash already asks "how often would this analysis say something striking when nothing is going on?" For a quote the question becomes:
"with this series, and free choice of start year, group and measure, how often could somebody say something this striking when nothing is going on?" If the answer
is 60%, the quote is weak evidence, even if the number is right. It could also show what the same series says for every other start year.

The first step is built: [`check_claim`](../docs/check-a-claim.md) takes a public series and a claim such as "up 30% since 2015". It reports whether the number is right, whether such a
change is unusual for that series, and how much the answer depends on the start year.

Possible next steps:

- **Claims about the order**, such as "the largest rise of all regions" or "second in the country". The table with all regions is there now (`by=`).
- **Two claims in one sentence**: split them, and check both. This is why most news sentences are refused now.
- **The arithmetic**, without any table: poll leads inside the margin of error, "doubled" from 1 to 2 cases.
- **Fetching the series** from public sources, and a web page where anyone can paste a claim.

To be careful about: judge the claim, never the person; say "cannot be checked" when that is so; show the working, so that readers can judge for themselves;
"misleading" is an opinion, "every start year but this one gives a smaller rise" is a fact.
