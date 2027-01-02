# Check a claim

Use this when someone quotes a statistic, such as "up 30% since 2012", and you have the public numbers that it comes from.

**On this page:** [the idea](#the-idea) · [step by step](#step-by-step) · [read the report](#read-the-report) · [see it in a chart](#see-it-in-a-chart) ·
[what you can ask](#what-you-can-ask) · [when something is left open](#when-something-is-left-open) · [one region out of many](#one-region-out-of-many) · [a claim from the news](#a-claim-from-the-news-road-deaths) · [several claims at once](#several-claims-at-once) · [other things that mislead](#other-things-that-mislead) · [when it will not run](#when-it-will-not-run) ·
[good to know](#good-to-know) · [options](#options)

## The idea

A quoted number can be right and still give the wrong picture. Three things can go wrong, and statcrash checks each of them:

1. **The number.** Does the table give it?
2. **The start.** Was 2012 an unusual year? Then "since 2012" says more about 2012 than about now.
3. **Ordinary ups and downs.** Would a series in which nothing lasting happens show such a change now and then?

It judges the claim, never the person. A number can be picked by accident.

## Step by step

The table holds the area of Arctic sea ice each September, in millions of square kilometres.

```python
import pandas as pd
import statcrash as sc

table = pd.read_csv("examples/sea_ice.csv")      # columns: year, extent

print(sc.check_claim("Arctic sea ice is up more than 30% since 2012", table))
```

Write the claim in plain English, with one claim at a time. The table needs a column with years or dates and a column with numbers. If it has more than one column of
numbers, name the right one: `sc.check_claim(claim, table, "extent")`.

A dictionary works too, which is handy for a few numbers from a website: `sc.check_claim("up 32% since 2010", {2010: 50, 2015: 58, 2020: 66})`.

## Read the report

```text
RESULT: The number is right, but it depends on the start: counted from the average of 2010 to 2014, it is up
        2.6%, and ordinary ups and downs give this easily.

The claim:   "Arctic sea ice is up more than 30% since 2012"
Read as:     extent rose by more than 30% between 2012 and 2026, the last year in the table
```

**Always look at "Read as".** It shows how your sentence was understood. If that is not what was meant, write the claim more simply.

```text
1. IS THE NUMBER RIGHT? Yes.
   Extent went from 3.57 in 2012 to 4.81 in 2026: up 1.24, or 35%.
```

Rounding is allowed for: 35.4% may be quoted as 35%, and words such as "about" and "more than" count. If the number is wrong, the report says what would make it right,
for example another start year, or percentage points instead of percent.

```text
2. DOES IT DEPEND ON THE START? Yes, the start decides it.
   2012 was low for its time. Counted from the average of 2010 to 2014, the change is up 2.6% instead of up
   35%.
   A straight line through all years from 2012 to 2026 goes up 1.3%.
   35 of the 46 other start years give no rise at all.

   start               extent   change to 2026
   1979                7.05     down 32%
   1994                7.14     down 33%
   2010                4.87     down 1.2%
   2011                4.56     up 5.5%
   2012 <- the claim   3.57     up 35%
   2013                5.21     down 7.7%
   2014                5.22     down 7.9%
   2025                4.75     up 1.3%
```

2012 had the least ice of all years in the table. Any year looks good next to it.

```text
3. COULD IT BE ORDINARY UPS AND DOWNS? Yes, easily.
   In made-up series that move like this one but have no lasting change, two years this far apart differ this
   much, up or down, in 6% of cases.
   All years from 2012 to 2026 together tell more than two of them: a line as steep as theirs appears in 83%
   of cases.
   With a start picked to suit the claim, that is more than 99%. 2012 stands out from the years around it, so
   this is the number to look at.
```

| Answer | Meaning |
|---|---|
| **Not likely** | Series without a lasting change do this in at most 5% of cases, even when the start is picked to suit the claim. |
| **Not likely, unless the start was picked** | At most 5% for this start, but more if someone chose the best one. |
| **Perhaps** | 5% to 20%. |
| **Yes, easily** | More than 20%. |

The report ends with a sentence that the table does support:

```text
A FAIR WAY TO SAY IT
   Extent: 4.81 in 2026, up 35% from 3.57 in 2012, and up 2.6% from the average of 2010 to 2014. Changes like
   this are common in this series.
```

## See it in a chart

```python
report = sc.check_claim("Arctic sea ice is up more than 30% since 2012", table)

report.save("sea-ice.html")      # a page with the chart and the whole report: open it in a browser, or send it to someone
report.save("sea-ice.svg")       # only the chart, for a document or a slide
```

![The chart of this claim. The ice shrank from 7 to below 5 since 1979. 2012 is the lowest year of all, and the claim starts there.](images/sea-ice.svg)

- **The headline is the result**, not the claim. People remember what is largest, so a wrong claim is never the headline.
- **Blue** is the stretch that the claim is about. **Grey** is what the claim leaves out.
- **The dashed line** is the average of the years around the start. Here, 2012 lies far below it.

The chart depends on the claim. A claim about the biggest rise or fall gets bars, one for each change. If the claim is wrong because of one year, that year is marked. If the scale does not start at
zero, the chart says so.

In a notebook such as Jupyter, write `report` as the last line of a cell to see the text and the chart together, or `report.chart()` for the chart alone.

SVG pictures stay sharp at any size, and Word, PowerPoint and browsers show them. For `.png` or `.pdf`, first install matplotlib: `pip install matplotlib`.

## What you can ask

| Kind of claim | Examples |
|---|---|
| A change | "up 30% since 2015", "fell by a third between 2010 and 2020", "has doubled in the last ten years", "3 percentage points higher than in 2008", "fell from 6.1% to 4.2% between 2013 and 2022" |
| A change per year | "up 2% a year since 2010", "warmed by 0.2 degrees per decade since 1970" |
| A month or a quarter | "rose 7.1% in the year to June", "fell 3% on the previous month", "grew by 0.5% in the second quarter of 2025", "rose to 4.3% in the three months to May" |
| No change | "has not risen since 1998", "unchanged since 2015" |
| The highest or lowest | "the highest since 2008", "a record low", "a 40-year high", "more than in any year since 1990" |
| The biggest change | "the biggest fall since 2008", "rose by a record 12% in 2021", "the slowest growth in two years" |
| The first | "the first rise in three years", "above 6% for the first time since 2008" |
| A run | "the fifth rise in a row", "has fallen every year since 2012", "fell for the third month in a row" |
| A level | "it was 12.3 in 2020", "1,200 people died on the roads in 2024", "one in five adults smokes" |

For months and quarters, the table needs months or quarters too. Dates such as `2025-06`, `2025 Q2` and `June 2025` all work. "Rose for the third year in a row in June" compares
each June with the June before.

"Has not risen since 1998" gets a question of its own: if the earlier rise had simply gone on, would you still see such a pause now and then?

**It stops when it is not sure** what a sentence means. That happens often with long sentences from news articles, so shorten them to the claim itself. If it can read one part
of a sentence, the message quotes that part, so that you can paste it back in. If it leaves out words that hold no other claim, the report lists them under "Left out".

## When something is left open

Many claims do not say everything. The report then tells you what it did:

```python
prices = {"2024-05": 206, "2024-06": 210, "2025-05": 228, "2025-06": 231}

print(sc.check_claim("Prices rose 10% in June", prices))
```

```text
1. IS THE NUMBER RIGHT? Yes.
   The value went from 210 in Jun 2024 to 231 in Jun 2025: up 21, or 10%.
   The claim does not say what Jun 2025 is compared with. This uses Jun 2024. Compared with May 2025, the
   value is up 1.3%, which does not fit.
```

| Left open | What it does |
|---|---|
| "Rose 10% in June": since May, or since last June? | Tries both, uses the one that fits, and gives the other as well. |
| "Is the highest since 2008", with a monthly table: the last whole year, or the latest month? | Tries both, and says which one fits. |
| "In June", without a year | Takes the last June in the table. |
| "In the year to June": one June against the other, or twelve months against the twelve before? | Tries both, and says which one fits. |
| "2% a year": from the first to the last year, or along a line through all years? | Both are in use, so either may fit. The report gives both. |
| "The biggest fall": in numbers, or in percent? | Either may fit. The report says so if only one does. |

## One region out of many

"Income in Maine is up 42%" can be right and still say little about Maine. With so many states, one of them always has the largest rise. If you have the table with all of them, add `by=`.
This one holds the middle household income of each state, without the effect of inflation, from the US Census Bureau. It counts the District of Columbia as a state, which makes 51:

```python
states = pd.read_csv("examples/state_income.csv")      # columns: state, year, income

print(sc.check_claim("Household income in Maine is up 42% since 2015", states, by="state"))
```

```text
RESULT: The number is right, but with 51 states to choose from, ordinary ups and downs easily give one like
        this.
```

The report gets a part of its own about this:

```text
4. DOES IT STAND OUT AMONG THE 51 STATES? Not clearly.
   This is the largest rise of all 51 states.
   The average of all 51 states went up 18%. The middle half of them went from up 12% to up 23%.
   Compared with the average of the others, Maine went up 21%.
   In made-up tables in which no state moves away from the others for good, the one that stands out most
   strays this far in 41% of cases. Each state is measured by its own ups and downs, because some jump about
   more than others.
```

These incomes come from a survey, so the numbers of single states jump about. That is why even the largest rise of all does not show that something special happened in Maine.

The chart then has a second part with all of them:

![The chart of the claim about Maine. The upper part shows the income in Maine since 1984. The lower part shows the change since 2015 in all 51 states: Maine ends highest, above a wide band of other states.](images/maine.svg)

| Answer | Meaning |
|---|---|
| **Yes** | Ordinary ups and downs give a table with one like this in at most 5% of cases, however the region was chosen. |
| **Perhaps** | 5% to 20%. |
| **Not clearly** | More than 20%. With so many to choose from, one like this is easy to find. |
| **No, others show much the same** | At least half of the change is there in the average of the others too. For a record or a run: the same is true of at least a quarter of the others. |

It works for regions, schools, products, age groups and anything else that a table has many of. For records and runs, the report names the others of which the same is true, and says how many you
would expect from ordinary ups and downs alone.

**Tables of any shape will do:**

| Your table | What to write |
|---|---|
| One row for each region and year | `by="region"` |
| One row for each region, one column for each year | `by="region"` |
| One row for each year, one column for each region | `by="columns"`, or a list of the columns |
| `{"Maine": {2015: 66990, ...}, "Ohio": {...}}` | Nothing: it is clear already |

**The name.** The region is found in your sentence. Small differences do not matter: "Hawkes Bay" finds "Hawke's Bay", and "Otago" finds "Otago Region". If your sentence uses another name, or none,
add `group="Otago Region"`.

**Keep all regions in the table**, also the ones that nobody talks about. The answer depends on how many there were to choose from. A row such as "Total" is left out, and the report says so.

## A claim from the news: road deaths

On 1 January 2027, NZ Police said that 311 people died on New Zealand roads in 2026: 40 more than in 2025, the first rise since 2022, and "a concerning reversal of the progress made in recent years". `examples/nz_road_deaths.csv` holds the yearly counts of the Ministry of Transport (2025 and 2026 are still provisional). The script `examples/nz_road_deaths.py` checks the whole story at once: see [several claims at once](#several-claims-at-once).

```python
deaths = pd.read_csv("examples/nz_road_deaths.csv")      # columns: year, deaths

print(sc.check_claim("Road deaths rose by 15% in 2026", deaths))
```

```text
RESULT: The number is right, but ordinary ups and downs give this easily.
```

The number is right. But 6 of the 15 earlier changes from one year to the next were as large, and ordinary ups and downs give one this size in 35% of cases. So the rise is real, and it is not by itself a sign of a turn.

The start matters too. The same change, told as "up 15% since 2025", rests on a year that was low:

```python
print(sc.check_claim("Road deaths are up 15% since 2025", deaths))
```

```text
RESULT: The number is right, but it depends on the start: counted from the average of 2022 to 2024, it is down
        7.2%, and ordinary ups and downs give this easily.
```

A claim that starts at the peak in 2018 gives the opposite picture: down 18%. Neither a rise nor a fall is clear from 17 yearly counts. The Police statement is accurate, and it is one-sided.

The report also gives the chance for a rise only: 17%, against 35% for a change in either direction. The verdict uses both directions, because a news story can pick whichever way the change went. Use the smaller figure only if the direction was set before anyone looked at the data.

Two things the table cannot settle. It cannot say whether the provisional counts of 2025 and 2026 will change, and the earlier years are final, so the comparison is not quite like for like. And statcrash checks numbers only: the other claims in the Police statement, such as "over 50% of fatal crashes on roads of 80 km/h or more", need other tables.

## Several claims at once

A story has several claims. `check_article` checks each one against its own table and gives a short report, with the evidence:

```python
source = sc.Source("Ministry of Transport", provisional=[2025, 2026])     # optional: where the table comes from

story = [
    "Road deaths rose by 15% in 2026",
    "Road deaths are up 15% since 2025",
    {"claim": "Over 60% of fatal crashes involved speed", "data": None, "why": "needs the table of causes, which was not published"},
]
print(sc.check_article(story, deaths, source=source, title="NZ road deaths in 2026"))
```

```text
ARTICLE CHECK: NZ road deaths in 2026
```

Each claim gets one verdict, from rules that are the same for everyone:

| Verdict | When |
|---|---|
| **supported** | The number is right, and nothing speaks against the claim. |
| **supported, unclear whether unusual** | The number is right, and a change like this shows in 5% to 20% of series with no lasting change, or the series is too short to tell. |
| **supported, not unusual** | The number is right, and such a series shows a change like this in more than 20% of cases. |
| **supported, but misleading** | The number is right, but the start decides it, a season or growth elsewhere makes it, or other groups show the same. |
| **not supported** | The table gives another number. |
| **not checkable** | There is no table, or the claim cannot be read with certainty. The claim stays in the report. |

Under each verdict are the numbers, how often ordinary ups and downs give such a change, and the source. Years that you call provisional are flagged when a claim rests on them. Without a `source`, the report says so.

A sentence is checked against the `table` that you give. List only claims that it can answer, and say `"data": None` for the others: a claim about something else can match the wrong numbers by accident. Each claim can also have a table of its own, as `(sentence, table)` or as `{"claim": ..., "data": ..., "source": ...}`, and the options of `check_claim` (`value=`, `by=`, `per=` and so on) work in the dictionary too. `report.rows[0].report` is the full report of `check_claim`, `report.to_dict()` and `report.save("story.json")` keep it as data, and `report.save("story.txt")` as text.

## Other things that mislead

- **The population or prices grew too.** Name the column to divide by: `per="population"`. The report then says, for example, that crimes rose by 20% but fell by 20% per
  person.
- **An unfinished year** is left out if your table has months, even if only December is missing, and the report says so.
- **Different months.** "Up 35% from January to July" may happen every year. If your table has months, the report says how much of the change is the season.
- **An old claim.** Add `said=2013` to judge it by what was known in 2013. The report mentions what happened since.

## When it will not run

| Message | Cause and cure |
|---|---|
| `I cannot read this claim with certainty` | The message says what is unclear. Write the claim more simply, for example "up 30% since 2015". |
| `I can read this part on its own: ...` | The sentence holds something else that it cannot read. If that part is the claim you mean, use it alone. |
| `I see more than one claim` | Give the claims one at a time. |
| `the claim is about months, and the table has none` | Use a table with months, or a claim about years. |
| `since when?` | The claim has no period. Add one, but only if the source gives it: a claim without a period cannot be checked. |
| `which column holds the numbers?` | Name it: `value="deaths"`. |
| `This claim cannot be checked with this table` | The table does not cover the years, or a percentage would be of a number at or below zero. |
| `the claim names none of the 51 states` | Name the state as the table does, or add `group=`. |

If each year has several rows, such as one per country, their average is used and the report says so. If the claim is about one of them, add `by="country"`.

## Good to know

- **It checks the claim against your table.** It cannot tell whether the table is the right one, or whether the way of counting changed. That is often where the real dispute is.
- **It does not know why something changed.** It looks at the numbers alone. What is known about the causes can settle a question that the numbers leave open.
- **"Yes, easily" does not mean that nothing changed.** It means that this table does not show it.
- **Short series say little.** With 15 years, only large changes stand out from ordinary ups and downs.
- **All regions count the same** in the average of all regions, whether they are large or small.
- **English only**, so far.

## Options

| Option | What it does |
|---|---|
| `value="extent"`, `time="year"` | Name the columns. Worked out for you when there is only one candidate. |
| `by="state"` | The column that says which region, school or product a row belongs to. See [one region out of many](#one-region-out-of-many). |
| `group="Maine"` | The one that the claim is about, if the sentence does not name it. |
| `per="population"` | Divides by another column, or by a series of its own. |
| `said=2013` | The year in which the claim was made. |
| `how="sum"` | Adds up the numbers of each year. The default is their average (`"mean"`), and `"median"` works too. |
| `seed=1` | Uses other made-up series. The answer should hardly change. |

The report is also an object: `report.ok`, `report.number`, `report.start_year`, `report.ups_and_downs`, `report.chance`, `report.group.answer`, `report.group.chance`, and `report.to_dict()` for saving as JSON.
`report.save("claim.html")` writes it to a file, and `report.chart()` gives [the chart](#see-it-in-a-chart).
