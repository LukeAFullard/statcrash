"""Reading a quoted statistic: "up 30% since 2015" becomes a direction, an amount and a period. What is not understood is never guessed."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
                                    "eighteen nineteen twenty".split())} | {"a": 1, "an": 1, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
                                                                           "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "dozen": 12}
ORDINALS = {w: i + 2 for i, w in enumerate("second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split())}
PARTS = {"half": 50.0, "third": 100 / 3, "quarter": 25.0, "fifth": 20.0, "sixth": 100 / 6, "eighth": 12.5, "tenth": 10.0}
FOLDS = {"doubled": 2, "doubling": 2, "double": 2, "twice": 2, "tripled": 3, "trebled": 3, "tripling": 3, "triple": 3, "quadrupled": 4, "quintupled": 5}
UP = ("rise rises rose risen rising up increase increases increased increasing grow grows grew grown growing growth jump jumps jumped surge surges surged "
      "soar soars soared climb climbs climbed gain gained gains swelled ballooned rocketed spiked warmed warming").split()
DOWN = ("fall falls fell fallen falling down drop drops dropped dropping decrease decreases decreased decreasing decline declines declined declining reduce "
        "reduced reduction reductions cut cuts shrink shrank shrunk shrinking plunge plunged plummeted slumped slashed tumbled lost loss losses "
        "cooled cooling").split()
MORE, FEWER = "more higher greater larger bigger".split(), "fewer less lower smaller".split()
MOST = "highest largest biggest greatest most hottest warmest wettest longest".split()
LEAST = "lowest smallest fewest least coldest coolest driest shortest".split()

_N = r"(?:\d+(?:\.\d+)?)"
_W = "(?:" + "|".join(sorted(WORDS, key=len, reverse=True)) + ")"
_COUNT = rf"(?:{_N}|{_W})"
_MONTH = "(?:" + "|".join(rf"{m[:3]}(?:{m[3:]})?" if m != "may" else "may" for m in MONTHS) + ")"
_YEAR = r"(?<![\d.])(?:1[0-9]\d\d|20\d\d)(?:\s?[/-]\s?\d\d(?!\d))?(?!\d|~|%|\.\d|\s?(?:points|times|fold|more|fewer|people|deaths|cases)\b)"
_DATE = rf"(?:(?:the\s+)?(?:start|beginning|end|year)\s+(?:of\s+)?)?(?:{_MONTH}\s+)?{_YEAR}"
_SPAN = r"(?:year|month|decade)s?"
_HEDGE = (r"(?:(?P<least>more than|greater than|over|at least|upwards of|in excess of|no less than|above|just over)|(?P<most>up to|as much as|as many as|at most|no more than|less than|fewer than|lower than|under|below)|"
          r"(?P<near>almost|nearly|just under|close to|approaching)|(?P<about>about|around|roughly|approximately|some|circa|an estimated))\s+(?:a\s+)?")


class NotUnderstood(ValueError):
    """The sentence could not be read with certainty."""


@dataclass(frozen=True)
class When:
    year: int
    month: int | None = None

    def __str__(self):
        return f"{MONTHS[self.month - 1].capitalize()} {self.year}" if self.month else str(self.year)


@dataclass
class Claim:
    """What a sentence says, in numbers.

    ``kind`` is "change" (up 30%), "flat" (has not risen), "record" (the highest since), "run" (the third rise in a row) or "level" (it was 12).
    """

    text: str
    kind: str
    direction: int = 0  # 1 up, -1 down, 0 not said
    amount: float | None = None  # 30 for "30%"; the end is this many times the start for unit "times"
    unit: str | None = None  # "percent", "points", "number" or "times"
    bound: str | None = None  # "least", "most", "near" or "about"
    step: float = 1.0  # the last digit that was given: 0.1 for 3.5
    start: object = None  # When, "first" or None
    end: object = None  # When, or None for the last one in the table
    back: tuple | None = None  # (10, "year"): that long before the end
    values: tuple | None = None  # "from 12 to 15"
    level: float | None = None
    level_step: float = 1.0  # the last digit of the end value in "rose by 30% to 12.5"
    run: int | None = None
    word: str = ""  # the word that gave the direction or record
    ignored: list = field(default_factory=list)


def _count(s):
    return float(s) if s[0].isdigit() else float(WORDS[s])


def _step(s):
    return 10.0 ** -len(s.split(".")[1]) if "." in s else 1.0


def _when(s):
    m = re.search(_YEAR, s)
    year, rest = int(m[0][:4]), re.sub(r"\D", "", m[0][4:])
    if rest and int(rest) != (year + 1) % 100:
        raise NotUnderstood(f"is {m[0]!r} one year or a period? Write 'from {year} to ...'")
    month = re.search(rf"\b{_MONTH}\b", s)
    return When(year, 1 + [x[:3] for x in MONTHS].index(month[0][:3]) if month else None)


class _Text:
    """The sentence, from which every part that has been understood is taken out."""

    def __init__(self, text):
        s = " " + text.lower().translate({0x2019: "'", 0x2018: "'", 0x201C: '"', 0x201D: '"', 0x2013: "-", 0x2014: " - ", 0x2212: "-", 0xA0: " "}) + " "
        s = re.sub(r"^ (?:download this chart )?(?:figure|table|chart|graph) \d+[.:]? ", " ", s)
        s = re.sub(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?![\d.])", lambda m: m[0].replace(",", "") + "~1~", s)  # 1,900 is never a year
        s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
        s = re.sub(r"\b(made|make|makes|making|set|end|ended|ends|build|built|give|gave|taken|take|pick|picked|sign|signed|follow|speed|back) up\b", r"\1", s)
        s = re.sub(r"\s*(?:percentage[- ]points?|per ?cent(?:age)? points?|% points?|\bppts?\b|\bpp\b)", " points", s)
        s = re.sub(r"\s*(?:per ?cent\b|\bpct\b|(?<=\d)\s?pc\b|\s%|%)", "%", s)
        s = re.sub(r"\b(?:nz|us|au|a|ca|c|hk|sg)(?=\$\s?\d)", "", s)
        s = re.sub(r"([£$€])\s?(\d+(?:\.\d+)?)\s?(m|bn|b|k|tn)\b", lambda m: m[2] + {"m": " million", "bn": " billion", "b": " billion", "k": " thousand",
                                                                                  "tn": " trillion"}[m[3]], s)
        s = re.sub(r"[£$€]", "", s)
        s = re.sub(rf"\b({_N})(bn|k|tn)\b", lambda m: m[1] + {"bn": " billion", "k": " thousand", "tn": " trillion"}[m[2]], s)
        m = re.search(rf"\b{_N}m\b", s)
        if m:
            raise NotUnderstood(f"is {m[0]!r} in millions or in metres? Write {m[0][:-1]!r} followed by the word")
        for word, k in (("thousand", 1e3), ("million", 1e6), ("billion", 1e9), ("trillion", 1e12)):
            s = re.sub(rf"({_N})(?:~1~)?\s?{word}\b", lambda m, k=k: f"{_plain(float(m[1]) * k)}~{_plain(_step(m[1]) * k)}~", s)
        s = re.sub(r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[- ](one|two|three|four|five|six|seven|eight|nine)\b",
                   lambda m: str(WORDS[m[1]] + WORDS[m[2]]), s)
        s = re.sub(r"\b(?!(?:mid|early|late|pre|post)-)[a-z]+-?\d+(?:\.\d+)?\b(?!%)", " ", s)  # names such as CO2 and Covid-19
        self.s = re.sub(r"\s+", " ", s)

    def take(self, pattern):
        """The first match of ``pattern``, which is then taken out of the sentence."""
        m = re.search(pattern, self.s)
        if m:
            self.s = self.s[: m.start()] + " | " + self.s[m.end():]
        return m

    def has(self, words):
        found = [w for w in re.findall(r"[a-z']+", self.s) if w in words]
        return found[0] if found else None


def _plain(v):
    return f"{v:.10f}".rstrip("0").rstrip(".") if v < 1e15 else repr(v)


_NUMBER = rf"(?<![\w.])-?{_N}(?:~[\d.]+~)?"


def _value(s):
    """(number, its last digit) of a number, perhaps written as 3~0.1~ for 3.0 million."""
    s = s.strip().rstrip("%")
    if "~" in s:
        v, step, _ = s.split("~")
        return float(v), float(step)
    return float(s), _step(s)


def read_claim(text):
    """Turn a sentence such as "Exports have risen by 30% since 2015" into a ``Claim``.

    It understands changes ("up 30%", "doubled", "down by a third", "from 12 to 15", "3 percentage points higher"), flat stretches ("has not
    risen since 2010"), records ("the highest since 2008", "a record low"), runs ("the fifth rise in a row") and levels ("12.3 in 2020").
    It stops when something could be meant in more than one way.
    """
    if not isinstance(text, str) or not text.strip():
        raise NotUnderstood("the claim must be a sentence, such as 'up 30% since 2015'")
    t, c = _Text(text), Claim(text.strip(), "change")
    if re.search(r"\b(?:will|would|expected|forecast|projected|could|by 20[3-9]\d|target)\b", t.s):
        raise NotUnderstood("this is about the future or a possibility, and no table can show that")
    m = re.search(rf"\b(?:largest|biggest|greatest|smallest|fastest|slowest|sharpest|steepest|strongest|worst)(?: [a-z-]+)? (?:{'|'.join(UP + DOWN)})\b", t.s)
    if m:
        raise NotUnderstood(f"{m[0]!r} is a record for changes, which I cannot check yet. A table of the changes themselves would do, with 'highest' or 'lowest'")
    m = t.take(rf"\b({'|'.join(MORE + FEWER)})\b(?=.*\bthan (?:ever|at any (?:time|point)))")
    if m:
        t.s = re.sub(r"\bthan (?:ever(?: before)?|at any (?:time|point))", "highest ever" if m[1] in MORE else "lowest ever", t.s)
        t.s = re.sub(r"ever in history|ever since(?= records)", lambda m: m[0].replace("ever ", ""), t.s)
    m = re.search(r"\b(?:but|while|whereas|although|however|despite|respectively)\b", t.s)
    if m:
        raise NotUnderstood(f"{m[0]!r} joins two claims. Give one at a time")
    m = re.search(r"\b(?:straight|consecutive|successive) (?:quarter|week|day|time|season|decade|cohort)s?\b|\b(?:quarter|week|day|time|season|decade)s? (?:in a row|running)\b", t.s)
    if m:
        raise NotUnderstood(f"I can check runs of years or months only, not {m[0]!r}")
    m = re.search(rf"\bfirst (?:time\b|(?:[a-z-]+ )?(?:{'|'.join(UP + DOWN)})\b)", t.s)
    if m:
        raise NotUnderstood(f"{m[0]!r} says something about all the changes before it, which I cannot check yet")
    _runs(t, c)
    run = c.back
    _dates(t, c)
    if run and (c.back != run or c.start is not None):
        raise NotUnderstood(f"I see two periods, a run of {c.run} and {c.start or f'the last {c.back[0]} {c.back[1]}s'}. Give one of them")
    _records(t, c)
    if re.search(rf"{_N}%?\s?(?:-|to|or)\s?{_N}%", t.s) and not re.search(r"\bfrom\b", t.s):
        raise NotUnderstood("this gives a range of numbers. Test one of them at a time, or write 'at least' or 'up to'")
    _amounts(t, c)
    _directions(t, c)
    if c.kind == "change" and c.amount is not None and re.search(r"\b(?:per|each|every|a) (?:year|decade|month)\b|\bannually\b|\ban average of\b", t.s):
        raise NotUnderstood("this is an amount per year, which I cannot check yet. Give the change over the whole period")
    m = re.search(r"\b(?:since|between|until|prior to)\b", t.s)
    if m:
        raise NotUnderstood(f"I do not understand the period after {m[0]!r}. Write the year or the month, such as 'since 2015'")
    left = re.findall(r"\d[\d.]*%?", re.sub(r"~[\d.]+~", "", t.s))
    if left:
        raise NotUnderstood(f"I do not know what to do with {left[0].rstrip('.')!r} in this sentence. Give one claim at a time, and leave out "
                            "numbers that are not part of it")
    return c


def _dates(t, c):
    loose = re.search(r"\b(?:\d{4}s|(?:first|second|third|fourth|last|1st|2nd|3rd|4th) (?:quarter|half)|q[1-4]|financial year|tax year|under (?:the )?[a-z]+ (?:government|"
                      r"administration))\b", t.s)
    if loose:
        raise NotUnderstood(f"I cannot turn {loose[0]!r} into a date. Write the year or the month, such as 'since 2015' or 'since March 2015'")
    if re.search(r"\b(?:year[- ]ending|ye|12 months ending) ", t.s):
        raise NotUnderstood("'year ending' means a total over twelve months. Make a table of those totals and name the years")
    some = r"(?: [a-z]+){0,3}"
    m = t.take(rf"\bfrom ({_NUMBER}%?){some} in ({_DATE}) to ({_NUMBER}%?){some} in ({_DATE})\b")
    back = None if m else t.take(rf"\bto ({_NUMBER}%?){some} in ({_DATE}),? (?:up |down |compared with )?from ({_NUMBER}%?){some} in ({_DATE})\b")
    if m or back:
        (a, first), (b, last) = ((m[1], m[2]), (m[3], m[4])) if m else ((back[3], back[4]), (back[1], back[2]))
        a, b = _value(a), _value(b)
        c.values, c.step, c.start, c.end = (a[0], b[0]), max(a[1], b[1]), _when(first), _when(last)
        if (c.end.year, c.end.month or 0) <= (c.start.year, c.start.month or 0):
            raise NotUnderstood(f"the claim ends in {c.end}, before it starts in {c.start}")
        return
    m = t.take(rf"\bin the (?:(?P<n>{_COUNT}) (?P<what>year|month)s?|year|month) to ({_DATE})\b")
    if m:
        c.end = _when(m[3])
        c.back = (int(_count(m["n"])), m["what"]) if m["n"] else (1, "month" if "month to" in m[0] else "year")
        return
    m = t.take(rf"\b(?:between|from) ({_MONTH}) (?:and|to) ({_MONTH} {_YEAR})\b")
    if m:
        c.end = _when(m[2])
        c.start = _when(f"{m[1]} {c.end.year}")
        if c.start.month >= c.end.month:
            c.start = When(c.end.year - 1, c.start.month)
        return
    pair = t.take(rf"\b(?:between|from|in the (?:years|period) (?:from )?)?\s*({_DATE})\s*(?:-|and|to|until|till|through)\s*({_DATE})\b")
    if pair:
        c.start, c.end = _when(pair[1]), _when(pair[2])
        if (c.end.year, c.end.month or 0) <= (c.start.year, c.start.month or 0):
            raise NotUnderstood(f"the claim ends in {c.end}, before it starts in {c.start}")
        return
    m = t.take(r"\b(?:since (?:the )?(?:records?|measurements?|data|counting|the series) (?:began|begins|started|start|existed?)|on record|in (?:recorded )?history|"
               r"of all time|ever(?: recorded| measured| seen)?)\b")
    if m:
        c.start = "first"
    m = t.take(rf"\bsince ({_DATE})\b")
    if m:
        if c.start:
            raise NotUnderstood(f"the claim has two starting points, {_when(m[1])} and the beginning of the table")
        c.start = _when(m[1])
    m = t.take(rf"\b(?P<how>(?:compared|relative) (?:with|to)|versus|vs\.?|against|than|as(?! of)|on|from|above|below|over|after)(?: it was| they were| there were)?(?: the)?(?: levels?)?"
               rf"(?: (?:in|of))? ({_DATE})(?: levels?)?\b")
    if m:
        if c.start is not None:
            raise NotUnderstood(f"the claim has two starting points, {c.start} and {_when(m[2])}")
        c.start = _when(m[2])
        if m["how"] in ("above", "below"):
            t.s = t.s.replace("|", "higher" if m["how"] == "above" else "lower", 1)
    at = t.take(rf"\b(?:in|by|during|for|as of) (?:the )?({_DATE})\b(?! levels?)")
    if at:
        c.end = _when(at[1])
    if isinstance(c.start, When) and c.end is not None and (c.end.year, c.end.month or 0) <= (c.start.year, c.start.month or 0):
        raise NotUnderstood(f"the claim ends in {c.end}, before it starts in {c.start}")
    if c.end is None:  # "2020 was the warmest year on record"
        m = t.take(rf"^ (?:the year )?({_DATE})(?= (?:was|is|saw|had|became|set|brought|ended)\b)")
        if m:
            c.end = _when(m[1])
    if c.start is None:
        for pattern, k in ((rf"\b(?:compared (?:with|to) |than |from |on )?({_COUNT}) ({_SPAN}) (?:ago|earlier|before)\b", 1),
                           (rf"\b(?:in|over|within|during|for|across) (?:the |its |their )?(?:last |past |previous |space of )?({_COUNT}) ({_SPAN})\b", 1),
                           (r"\b(?:in|over|within|during) (?:the )?(?:last|past|previous) ()(year|month|decade)\b", 1)):
            m = t.take(pattern)
            if m:
                n, what = _count(m[k]) if m[k] else 1.0, m[k + 1].rstrip("s")
                c.back = (int(n) * 10, "year") if what == "decade" else (int(n), what)
                break
    if c.start is None and c.back is None:
        if t.take(r"\b(?:year[- ]on[- ]year|year[- ]over[- ]year|(?:compared (?:with|to)|than|from|on|over) (?:the )?(?:last|previous|prior) year|annually|"
                  r"(?:last|this|the past|in a) year|yoy)\b"):
            c.back = (1, "year")
        elif t.take(r"\b(?:month[- ]on[- ]month|(?:compared (?:with|to)|than|from|on|over) (?:the )?(?:last|previous) month|(?:last|this|the past|in a) month)\b"):
            c.back = (1, "month")


def _records(t, c):
    m = (t.take(r"\b(?:record|all-time|\d+-year)[- ](highs?|lows?)\b") or t.take(r"\b(?:an? )?(?:new )?record (?:levels?|numbers?|amounts?)\b")
         or t.take(r"\b(?:an? )(?:new )?record\b") or t.take(r"\brecord(?= \d)"))
    if m:
        c.kind, c.word = "record", m[0].strip()
        c.direction = 1 if "high" in m[0] else -1 if "low" in m[0] else 0
        years = re.search(r"(\d+)-year", m[0])
        if years:
            c.back = (int(years[1]), "year")
        elif c.start is None and c.back is None:
            c.start = "first"
    else:
        m = t.has(MOST + LEAST + ["worst", "best"])
        if m and c.kind == "run":
            raise NotUnderstood(f"I see a record ({m!r}) and a run of {c.run} in one sentence. Give one claim at a time")
        if not m:
            return
        if re.search(rf"\b(?:{_COUNT}|{'|'.join(ORDINALS)}) (?:of the )?{m}\b", t.s):
            raise NotUnderstood(f"I can check who is first, not a group or a place further down such as {re.search(rf'[a-z0-9]+ (?:of the )?{m}', t.s)[0]!r}")
        if m in ("most", "least") and not re.search(rf"\b(?:the|at (?:its|their)) {m}\b", t.s):
            return
        if m == "most" and re.search(r"\bmost (?:[a-z]+ly|recent|common|important|of|likely)\b", t.s):
            return
        c.kind, c.word, c.direction = "record", m, 1 if m in MOST else -1 if m in LEAST else 0
        t.s = re.sub(rf"\b{m}\b", " | ", t.s, count=1)
    if c.start is None and c.back is None:
        raise NotUnderstood(f"{c.word!r} since when? Add 'since 2008', 'in 20 years' or 'on record'")


def _runs(t, c):
    n = rf"(?P<n>{_N}(?:st|nd|rd|th)|{'|'.join(ORDINALS)}|{_COUNT})"
    span = r"(?:annual |yearly |monthly )?(?P<span>year|month)?s?"
    what = r"(?P<what>rises?|falls?|increases?|decreases?|declines?|drops?)?"
    m = (t.take(rf"\b(?:for )?(?:an? |the )?{n} (?:straight |consecutive |successive ){span}\b") or
         t.take(rf"\b(?:for )?(?:an? |the )?{n} {span} ?{what} ?(?:in a row|running|in succession)\b"))
    if m:
        c.kind, c.run = "run", int(re.match(r"\d+", m["n"])[0]) if m["n"][0].isdigit() else int(ORDINALS.get(m["n"]) or WORDS[m["n"]])
        c.back = (c.run, m["span"] or "year")
        what = m.groupdict().get("what")
        if what:
            c.direction, c.word = (1 if what in UP else -1), what
        if c.run < 2:
            raise NotUnderstood("a run needs at least two years")
        return
    if t.take(r"\b(?:every|each)(?: single)? year(?= since| for| in| from| between| over)\b"):
        c.kind = "run"
        if not re.search(rf"\b(?:(?:since|from|between) (?:the )?{_DATE}|(?:in|over|for|of) (?:the )?(?:last |past )?{_COUNT} years)", t.s):
            raise NotUnderstood("every year since when? Add a year, such as 'every year since 2015'")


def _amounts(t, c):
    if c.kind == "run":
        return
    v = rf"({_NUMBER}%?)"
    m = t.take(rf"\bthere (?:were|was|are|is) {v}(?=.*(?:%| points|{'|'.join(MORE + FEWER)}))")
    if m:  # "there were 558,988 births in 2025, 1.5% fewer than in 2024"
        c.values, c.level_step = (None, _value(m[1])[0]), _value(m[1])[1]
    m = t.take(rf"\bfrom (?:about |around |just |only )?{v}(?: [a-z]+)? (?:\| )?(?:up |down )?to (?:about |around |just |only )?{v}")
    if m:
        a, b = _value(m[1]), _value(m[2])
        c.values, c.step = (a[0], b[0]), max(a[1], b[1])
        if re.fullmatch(r"(?:19|20)\d\d", m[1]) and re.fullmatch(r"(?:19|20)\d\d", m[2]):
            raise NotUnderstood(f"I see more than one period ({m[1]} to {m[2]}). Give one claim at a time")
    lone = re.search(r"(?<![\d.~-])(?:19|20)\d\d(?![\d%~]|\.\d)(?! (?:people|points|more|fewer|deaths|cases))", t.s)
    if lone:
        raise NotUnderstood(f"I cannot tell what {lone[0]} does here. If it is a year, write 'in {lone[0]}' or 'since {lone[0]}', and give one claim at a time")
    if c.kind == "record":  # "at 5.2%, the highest since 2008"
        m = t.take(rf"\b(?:at|of|to|with|is|was) (?:{_HEDGE})?{v}") or t.take(rf"(?<![\d.]){v}")
        if m:
            c.level, c.step = _value(m[m.lastindex])
        return
    m = None if c.values else t.take(rf"\b(?:from|than the) (?:about |around |just |only )?{v}") if t.has(UP + DOWN + MORE + FEWER) else None
    if m and c.start is None and c.end is not None:  # "a slight increase from 82% in 2024": the year belongs to the start
        raise NotUnderstood(f"{c.end} seems to be the start. Write the end too, such as 'from {m[1]} in {c.end} to ... in ...'")
    if m:
        c.values, c.step = (_value(m[1])[0], None), _value(m[1])[1]
    m = None if c.values else t.take(rf"(?<!up )\bto (?:about |around |just |only |a total of )?{v}")
    if m:  # "rose by 30% to 12 million"
        b = _value(m[1])
        c.values, c.level_step = (None, b[0]), b[1]
    hedge = rf"(?:{_HEDGE})?(?:by )?(?:{_HEDGE.replace('?P<least>', '?P<least2>').replace('?P<most>', '?P<most2>').replace('?P<near>', '?P<near2>').replace('?P<about>', '?P<about2>')})?"
    found = None
    for pattern, unit in ((rf"{hedge}(?P<v>{_NUMBER}) points\b", "points"), (rf"{hedge}(?P<v>{_NUMBER})%", "percent"),
                          (rf"{hedge}(?P<v>{_COUNT})(?:-| )?fold\b", "times"),
                          (rf"{hedge}(?P<v>{_COUNT}) times (?:as (?:many|much|high|large|big)|higher|more|larger|greater|bigger|lower|less|fewer|smaller)\b", "times"),
                          (rf"{hedge}(?P<v>{'|'.join(FOLDS)})\b", "fold"), (rf"{hedge}(?P<v>halved|halving)\b", "halved"),
                          (rf"{hedge}(?:by |a |an |one )*(?P<k>(?:two|three|four)[ -])?(?P<v>{'|'.join(PARTS)})s?\b(?! (?:year|month|time|quarter))", "part")):
        before = t.s
        m = t.take(r"\b" + pattern)
        if m:
            if unit in ("percent", "points", "part") and not _belongs(before, m, unit):
                raise NotUnderstood(f"I cannot tell what {m['v']}{'%' if unit == 'percent' else ''} says here. Put it next to its word, such as 'fell by 10%'")
            if found is not None:
                raise NotUnderstood("I see two amounts in this sentence. Give one claim at a time")
            found = unit, m
    if found is None and c.kind == "change" and (c.values is None or c.values[0] is None):
        directed, before = t.has(UP + DOWN) or re.search(rf"\b(?:{'|'.join(MORE + FEWER)})\b(?! than \d)", t.s), t.s
        m = t.take(rf"{hedge}(?P<v>{_NUMBER})(?!\d)") if directed else None
        if m and not _belongs(before, m, "number"):
            raise NotUnderstood(f"I cannot tell what {m['v'].split('~')[0]} says here. Put it next to its word, such as 'fell by 1,200'")
        found = ("number", m) if m else None
    if found is None:
        if c.values is None and not t.has(UP + DOWN):
            m = t.take(rf"{hedge}(?P<v>{_NUMBER})%?")
            if m:
                if c.start is not None or c.back is not None:
                    raise NotUnderstood("up, down, or simply that much? Write 'rose by ...', 'fell to ...' or 'was ... in 2020'")
                c.level, c.step = _value(m["v"])
                c.kind = "level"
                c.bound = next((k for k in ("least", "most", "near", "about") if m.groupdict().get(k)), None)
        return
    unit, m = found
    g = m.groupdict()
    c.bound = next((k for k in ("least", "most", "near", "about") if g.get(k) or g.get(k + "2")), None)
    if unit in ("percent", "points", "number"):
        (c.amount, c.step), c.unit = _value(g["v"]), unit
        if c.amount < 0:
            c.amount, c.direction, c.word = -c.amount, -1, "minus"
    elif unit == "times":
        c.amount, c.step, c.unit, c.bound = _count(g["v"]), _step(g["v"]) if g["v"][0].isdigit() else 1.0, "times", c.bound or "about"
        if t.has(DOWN + FEWER) or re.search(rf"\b(?:{'|'.join(FEWER)})\b", m[0].split(" times ")[-1]):
            c.direction = -1
        c.direction = c.direction or 1
        c.word = c.word or "times"
    elif unit == "fold":
        c.amount, c.unit, c.bound, c.direction, c.word = float(FOLDS[g["v"]]), "times", c.bound or "about", 1, g["v"]
    elif unit == "halved":
        c.amount, c.unit, c.bound, c.direction, c.word = 50.0, "percent", c.bound or "about", -1, g["v"]
    else:
        many = WORDS[g["k"][:-1]] if g["k"] else 1
        c.amount, c.unit, c.bound = many * PARTS[g["v"]], "percent", c.bound or "about"


def _belongs(s, m, unit):
    """Does this amount stand next to a word for a change: "rose overall by 6.4%", "a 4% increase", "1,200 fewer cars"?"""
    left, right = re.split(r"[,;()]", s[: m.start()])[-1], re.split(r"[,;()]", s[m.end():])[0]
    stop = {"and", "which", "that", "who", "where", "when", "were", "are", "has", "have", "had", "with", "ill"}
    before, after = re.findall(r"[a-z']+", left), re.findall(r"[a-z']+", right)
    by = "by" in m[0].split()
    far = (6 if by else 1) if unit == "number" else (8 if by else 4)
    for k, w in enumerate(reversed(before)):
        if w in UP + DOWN:
            return True
        if w in stop or k >= far:
            break
    for k, w in enumerate(after[: 2 if unit == "number" else 3]):
        if w in MORE + FEWER or w in UP + DOWN and (k == 0 or unit != "number"):
            return True
        if w in stop or w in ("of", "in"):
            break
    return False


def _directions(t, c):
    flat = t.take(r"\b(?:unchanged|(?:remained |stayed |been )?(?:flat|stagnant|the same(?! (?:year|time|period|month|way|age))|stable|steady)|stagnated|no change|not changed|hasn't changed|haven't changed)\b")
    ups, downs = "|".join(UP + MORE), "|".join(DOWN + FEWER)
    no = None if flat else t.take(rf"\b(?:no|not|n't|hasn't|haven't|never|stopped|without)(?: (?:been|any|significant|net|real|further|global))* (?:({ups})|({downs}))\b")
    if flat or no:
        if c.amount is not None or c.kind != "change":
            raise NotUnderstood("I cannot tell what is denied here. Say it without 'not'")
        c.kind, c.direction, c.word = "flat", 0 if flat else 1 if no[1] else -1, (flat or no)[0].strip()
        if c.start is None and c.back is None:
            raise NotUnderstood("since when? Add a period, such as 'since 2015'")
        return
    if re.search(r"\b(?:not|never|hasn't|haven't|didn't|isn't|no|nor|false|denied)\b", t.s):
        raise NotUnderstood("I cannot tell what is denied here. Say it without 'not'")
    if c.kind == "record":
        return
    strong = [(w, 1 if w in UP else -1) for w in re.findall(r"[a-z]+", t.s) if w in UP or w in DOWN]
    weak = [(w, 1 if w in MORE else -1) for w in re.findall(r"[a-z]+(?! than \d)", t.s) if w in MORE or w in FEWER]
    other = re.search(r"\bthan (?:the |its |their |in |on |at |for )*([a-z][a-z']*)", t.s)
    if other and c.kind != "level":
        raise NotUnderstood(f"this compares with something else ({other[0]!r}), and a claim about one series over time is all I can check")
    said = strong or weak
    ways = {k for _, k in said} | ({c.direction} if c.direction else set())
    if len(ways) > 1 and c.kind != "level":
        raise NotUnderstood(f"I see both a rise and a fall ({', '.join(w for w, _ in said)}). Give one claim at a time")
    if ways and c.kind != "level":
        c.direction, c.word = ways.pop(), c.word or said[0][0]
    if c.values and c.values[0] is not None and not c.direction:
        c.direction = 1 if c.values[1] > c.values[0] else -1
    if c.kind == "level":
        return
    if not c.direction:
        raise NotUnderstood("up or down? Add a word such as 'up', 'fell' or 'highest'")
    if c.start is None and c.back is None:
        if c.end is None:
            raise NotUnderstood("since when? Add a period, such as 'since 2015' or 'in the last ten years'")
        if not strong and c.word in MORE + FEWER:
            raise NotUnderstood(f"{c.word} than when? Write, for example, '{c.word} than in {c.end.year - 1}'")
        c.back = (1, "month" if c.end.month else "year")
    if c.kind == "change" and c.amount is None and c.values is None:
        c.unit = None  # only a direction: "crime is up since 2015"
