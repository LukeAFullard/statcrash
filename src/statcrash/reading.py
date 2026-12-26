"""Reading a quoted statistic: "up 30% since 2015" becomes a direction, an amount and a period. What is not understood is never guessed.

The sentence is taken apart in this order: numbers are written alike, every date and period becomes a mark, then records, runs, amounts and
directions are taken out. If a number is left over, reading stops. If the whole sentence cannot be read, its parts are tried one by one.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
                                    "eighteen nineteen twenty".split())} | {"a": 1, "an": 1, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
                                                                           "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "dozen": 12}
ORDINALS = {w: i + 2 for i, w in enumerate("second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split())}
PARTS = {"half": 50.0, "third": 100 / 3, "quarter": 25.0, "fifth": 20.0, "sixth": 100 / 6, "eighth": 12.5, "tenth": 10.0}
FOLDS = {"doubled": 2, "doubling": 2, "double": 2, "twice": 2, "tripled": 3, "trebled": 3, "tripling": 3, "triple": 3, "quadrupled": 4, "quintupled": 5}
UP_NOUNS = "rise rises increase increases growth jump jumps surge surges climb gain gains hike hikes expansion rebound".split()
DOWN_NOUNS = ("fall falls drop drops decrease decreases decline declines reduction reductions cut cuts plunge slump slumps loss losses contraction dip "
              "dips slide").split()
UP = UP_NOUNS + ("rose risen rising up increased increasing grow grows grew grown growing jumped surged soar soars soared climbs climbed climbing gained "
                 "swelled ballooned rocketed spiked warmed warming raise raises raised raising hiked expanded rebounded rebounds added adds boosted").split()
DOWN = DOWN_NOUNS + ("fell fallen falling down dropped dropping decreased decreasing declined declining reduce reduced shrink shrinks shrank shrunk "
                     "shrinking cutting plunged plummet plummets plummeted slumped slashed tumble tumbles tumbled lost cooled cooling contracted dipped slip slips "
                     "slipped slid sank sunk shed sheds lowered retreated").split()
MORE, FEWER = "more higher greater larger bigger".split(), "fewer less lower smaller".split()
MOST = "highest largest biggest greatest most hottest warmest wettest longest".split()
LEAST = "lowest smallest fewest least coldest coolest driest shortest".split()
STEEP, GENTLE = "largest biggest greatest fastest sharpest steepest strongest quickest worst".split(), "smallest slowest weakest".split()

_N = r"(?:\d+(?:\.\d+)?)"
_W = "(?:" + "|".join(sorted(WORDS, key=len, reverse=True)) + ")"
_COUNT = rf"(?:{_N}|{_W})"
_MONTH = "(?:" + "|".join(rf"{m[:3]}(?:{m[3:]})?" if m != "may" else "may" for m in MONTHS) + r")\b"
_YEAR = r"(?<![\d.])(?:1[0-9]\d\d|20\d\d)(?:\s?[/-]\s?\d\d(?!\d))?(?!\d|~|%|\.\d|s\b|\s?(?:points|times|fold|more|fewer|people|deaths|cases)\b)"
_QUARTER = r"(?:(?:the )?(?:first|second|third|fourth|final|1st|2nd|3rd|4th) quarter|q[1-4])"
_THREE = rf"(?:the )?(?:3|three)[- ]months?(?: period)? (?:to|ending|ended|until|through)(?: the end of)?(?: in)? {_MONTH}"
_ENDING = rf"(?:the )?(?:(?:year|(?:12|twelve) months)[- ](?:ending|ended|to the end of)|ye)(?: in)? {_MONTH}"
_POINT = rf"(?:{_QUARTER}(?: of)? {_YEAR}|{_YEAR} q[1-4]\b|{_THREE} {_YEAR}|{_ENDING} {_YEAR}|{_MONTH} {_YEAR}|{_YEAR})"
_DATE = rf"(?:(?:the )?(?:start|beginning|end|year|middle) (?:of )?)?{_POINT}"
_LOOSE = rf"(?:{_QUARTER}|{_THREE}|{_ENDING}|{_MONTH})(?! \d)"  # no year: the last one in the table
_WHEN = rf"(?:{_DATE}|(?:the )?(?:start|beginning|end) of {_LOOSE}|{_LOOSE})"
_SPAN = r"(?:year|month|quarter|decade)s?"
_OLD = r"(?:last|previous|prior|preceding)"
_HEDGE = (r"(?:(?P<least>more than|greater than|over|at least|upwards of|in excess of|no less than|above|just over|well over)|"
          r"(?P<most>up to|as much as|as many as|at most|no more than|less than|fewer than|lower than|under|below)|"
          r"(?P<near>almost|nearly|just under|close to|approaching)|(?P<about>about|around|roughly|approximately|some|circa|an estimated))\s+(?:a\s+)?")
_PLAIN = _HEDGE.replace("?P<least>", "?:").replace("?P<most>", "?:").replace("?P<near>", "?:").replace("?P<about>", "?:")
_FUTURE = (r"\b(?:will|would|could|might|should|expect(?:s|ed|ation|ations)?|forecasts?|project(?:ed|ion|ions)|predict(?:s|ed|ion|ions)?|target|outlook|"
           r"by 20[3-9]\d|next (?:year|month|quarter|decade|week|spring|summer|autumn|winter)|coming (?:year|month|decade)s?|set to|on track to|likely to|"
           r"due to (?:rise|fall|increase)|must|poised to|on course (?:to|for)|plan(?:s|ned|ning)? to|intend(?:s|ed)? to|aim(?:s|ed)? to|pledged? to|promised? to)\b|"
          r"(?<!continued )(?<!continue )(?<!continues )(?<!began )(?<!started )(?<!voted )(?<!decided )\bto (?:fall|rise|increase|grow|drop|decline|shrink|"
          r"climb|jump|double|halve|decrease)\b(?=.*(?:\d|\b(?:next|year|half|third)\b))")
_CONDITION = r"\b(?:if|unless|except|excluding|apart from|outside|not counting|leaving out|among the|one of the)\b"
_NO = r"\b(?:not|never|hasn't|haven't|didn't|isn't|wasn't|no|nor|false|denied|neither)\b"


class NotUnderstood(ValueError):
    """The sentence could not be read with certainty."""


@dataclass(frozen=True)
class When:
    """A year, a month, or the ``span`` months that end with this month. Without a year it is the last one in the table."""

    year: int | None
    month: int | None = None
    span: int = 1

    def __str__(self):
        if not self.month:
            return str(self.year)
        name = MONTHS[self.month - 1].capitalize()
        name = f"{name} {self.year}" if self.year else name
        if self.span == 3 and self.month % 3 == 0:
            return f"the {['first', 'second', 'third', 'fourth'][self.month // 3 - 1]} quarter" + (f" of {self.year}" if self.year else "")
        return f"the {self.span if self.span != 3 else 'three'} months to {name}" if self.span > 1 else name

    @property
    def order(self):
        return (self.year, self.month or 0) if self.year else None


@dataclass(frozen=True)
class Stretch:
    """Several years that are named together, such as the early 1990s."""

    first: int
    last: int
    name: str

    def __str__(self):
        return self.name


@dataclass
class Claim:
    """What a sentence says, in numbers.

    ``kind`` is "change" (up 30%), "flat" (has not risen), "record" (the highest since), "first" (the first rise since), "run" (the third rise in
    a row) or "level" (it was 12). With ``of="change"`` a record is about changes: the biggest fall since 2008.
    """

    text: str
    kind: str
    direction: int = 0  # 1 up, -1 down, 0 not said
    amount: float | None = None  # 30 for "30%"; the end is this many times the start for unit "times"
    unit: str | None = None  # "percent", "points", "number" or "times"
    bound: str | None = None  # "least", "most", "near" or "about"
    step: float = 1.0  # the last digit that was given: 0.1 for 3.5
    start: object = None  # When, Stretch, "first" or None
    end: object = None  # When, or None for the last one in the table
    back: tuple | None = None  # (10, "year"): that long before the end
    values: tuple | None = None  # "from 12 to 15"
    level: float | None = None
    level_step: float = 1.0  # the last digit of the end value in "rose by 30% to 12.5"
    run: int | None = None
    word: str = ""  # the word that gave the direction or record
    ignored: list = field(default_factory=list)  # parts of the sentence that were left out
    every: tuple | None = None  # (1, "year") in "3% a year"
    of: str = "value"  # "change" in "the biggest fall since 2008"
    gentle: bool = False  # the smallest or slowest change instead of the largest
    over: str | None = None  # "year" in "the biggest annual fall"
    open: bool = False  # it is not said what the end is compared with
    also: tuple | None = None  # (0.2, "percent", 0.1) in "fell by 57,000 (0.2%)"
    began: int | None = None  # 1997 in "since records began in 1997"
    same_month: bool = False  # "the highest for any August"
    percent: bool = False  # were the values or the level given in percent?
    end_bound: str | None = None  # "least" in "rose to more than 12"


@dataclass
class _Time:
    role: str  # "start", "in", "ref" (compared with), "window" (in the last ten years), "first" or "now" (last month)
    when: object = None
    back: tuple | None = None
    near: str | None = None  # "least" in "in more than 40 years"
    said: str = ""


def _count(s):
    return float(s) if s[0].isdigit() else float(WORDS[s])


def _step(s):
    return 10.0 ** -len(s.split(".")[1]) if "." in s else 1.0


def _when(s):
    m = re.search(_YEAR, s)
    year = int(m[0][:4]) if m else None
    rest = re.sub(r"\D", "", m[0][4:]) if m else ""
    if rest and int(rest) != (year + 1) % 100:
        raise NotUnderstood(f"is {m[0]!r} one year or a period? Write 'from {year} to ...'")
    q = re.search(r"\b(?:q([1-4])|(first|second|third|fourth|final|1st|2nd|3rd|4th) quarter)\b", s)
    if q:
        k = int(q[1]) if q[1] else {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3}.get(q[2], 4)
        return When(year, 3 * k, 3)
    month = re.search(rf"\b{_MONTH}", s)
    if month is None and year is None:
        raise NotUnderstood(f"{s.strip()!r} is not a date")
    span = 1 if month is None else 3 if re.search(r"(?:3|three)[- ]months?", s) else 12 if re.search(r"\b(?:ye|ending|ended|to the end of)\b", s) else 1
    return When(year, 1 + [x[:3] for x in MONTHS].index(month[0][:3]) if month else None, span)
_SAID = r"(?:said|says|say|found|finds|shows?|showed|reported|reports|claims?|claimed|estimates?|estimated|announced|warned|reveals?|revealed|confirmed|wrote|added that|argued|insisted)"


class _Text:
    """The sentence, from which every part that has been understood is taken out. Dates and periods leave a mark such as <a> behind."""

    def __init__(self, text):
        s = " " + text.lower().translate({0x2019: "'", 0x2018: "'", 0x201C: '"', 0x201D: '"', 0x2013: "-", 0x2014: " - ", 0x2212: "-", 0xA0: " ",
                                          0x202F: " ", 0x2009: " ", 0x200B: None, 0x2060: None, 0xAD: None, 0x3C: None, 0x3E: None}) + " "
        s = re.sub(r"^ (?:download this chart )?(?:figure|table|chart|graph) \d+[.:]? ", " ", s)
        s = re.sub(r"\bper 1(?:0*(?:[ ,]000)*)(?: 000)*(?![\d.,]*\d)(?: (?:people|population|persons?|inhabitants|live births|births|person-years|women|men|children))?", " ", s)
        s = re.sub(r"\baged? \d+(?: ?(?:-|to|and) ?\d+)?(?: years?)?(?: (?:and|or) (?:over|older|above|under|younger))?|\b\d+ ?(?:-|to) ?\d+[- ]years?[- ]olds?|"
                   r"\b(?:under|over)[- ]\d\ds\b|(?<=children )under(?: the age of)? \d+(?: years)?|(?<=people |adults )(?:under|over) \d\d(?= )", " ", s)
        s = re.sub(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?![\d.])", lambda m: m[0].replace(",", "") + "~1~", s)  # 1,900 is never a year
        s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
        s = re.sub(r"\b(made|make|makes|making|set|end|ended|ends|build|built|give|gave|taken|take|pick|picked|sign|signed|follow|speed|back) up\b", r"\1", s)
        s = re.sub(r"\b(handed|shut|step|stepped|shot|sat|settled?|broken?|turned?|hold|slow|slowed|wound|written|boiled?|stood|backed|passed) down\b", r"\1", s)
        s = re.sub(r"\b(?:record|mould|ground)[- ](?:setting|breaking|holding|keeping|holders?|labels?|sheets?)\b", " ", s)
        s = re.sub(r"\b(?:slowed|slowing|slows|slow|eased|easing|eases|moderated|softened|weakened|edged back|came down|come down)(?= (?:back )?(?:to|from) )", "fell", s)
        s = re.sub(r"\b(?:accelerated|quickened|picked|sped|strengthened|went up|gone up)(?= (?:back )?(?:to|from) )", "rose", s)
        s = re.sub(rf"\b({_N}) basis points?\b", lambda m: _plain(float(m[1]) / 100) + " points", s)
        s = re.sub(r"\s*(?:percentage[- ]points?|per ?cent(?:age)? points?|% points?|\bppts?\b|\bpp\b)", " points", s)
        s = re.sub(r"\s*(?:per ?cent\b|\bpct\b|(?<=\d)\s?pc\b|\s%|%)", "%", s)
        s = re.sub(r"\s?(?:°\s?c?|º\s?c?|degrees?(?: celsius| centigrade| c| fahrenheit)?)(?![a-z])", " ", s)
        s = re.sub(rf"\b({_N})(?:p|c)(?= |,|\.)", r"\1", s)  # pence, cents and degrees
        s = re.sub(r"(?<=\d) (?:tonnes?|kg|km|litres?|hectares|barrels) (?:of|per|a) (?=(?!year|month|decade))", " ", s)
        s = re.sub(r"\b(?:a|per) (?:litre|gallon|barrel|tonne|head|person|household|week|day|hour|kwh|share|kilo|square metre)\b", " ", s)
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
        s = re.sub(r"\b(?:a )?half (?:of )?(?:an? ?|one )?(?=%| points?\b)", "0.5", s)  # "half a per cent", "two and a half points"
        s = re.sub(rf"\b({_COUNT}) and (?:a half|0\.5)(?=%| (?:points|times|million|billion|years)\b)", lambda m: _plain(_count(m[1]) + 0.5), s)
        s = re.sub(rf"\b(?:a )?({_W})(?=%| points\b)", lambda m: _plain(WORDS[m[1]]), s)  # "two per cent"
        s = re.sub(rf"\b(minus|negative) (?={_N})", "-", s)
        s = re.sub(rf"\b({_COUNT}) (?:in|out of(?: every)?|of every) (5|10|20|100|four|five|six|seven|eight|nine|ten|twenty|hundred)\b(?! (?:{_SPAN}|days|weeks|hours|minutes|cases)\b)(?!~|\.\d|%)",
                   lambda m: f"about {_plain(100 * _count(m[1]) / _count(m[2]))}% of ", s)  # one in five
        s = re.sub(r"\b(?!(?:mid|early|late|pre|post|minus|q[1-4])-?)(?!q[1-4]\b)[a-z]+-?\d+(?:\.\d+)?\b(?!%)", " ", s)  # names such as CO2 and Covid-19
        s = re.sub(rf"(?<= )((?:from|to|at|was|were|is|are|of) (?:[a-z]+ )?{_N}(?:~[\d.]+~)?) (?:a|per) (?:year|month)\b", r"\1", s)  # "from 7 billion a year to ..."
        s = re.sub(r"\b(?:the )?(?:start|beginning) of (?:the|this) year\b", "january", s)
        s = re.sub(rf"\b({_words(MORE, FEWER)}) (?:a|per) (?:year|month)\b", r"\1", s)  # "50 more a month than in 2019"
        half = rf"(?:a|one|two|three)[ -](?:{'|'.join(PARTS)})s?"
        s = re.sub(rf"\bfrom ({half}) to ({half})\b", lambda m: f"from {_part(m[1])} to {_part(m[2])}", s)
        s = re.sub(rf"\b(since|on|ended|ending|until|to|from|by|after|a|her|his|the|its|their) ({_MONTH})\.? \d{{1,2}}(?:st|nd|rd|th)?(?![\d%~]|\.\d| (?:people|million|billion|points|{_MONTH}))", lambda m: f"{'in' if m[1] == 'on' else m[1]} {m[2]}", s)
        s = re.sub(rf"^ (?:on|in) {_MONTH}(?: {_YEAR})?,? (?=.*\b{_SAID}\b)", " ", s)  # the day on which it was said
        s = re.sub(rf"\b(three|3) months (?:ended|ending)(?: in)? (?={_MONTH})", r"\1 months to ", s)
        s = re.sub(rf"\bchristmas(?: day| eve)? (?={_YEAR})", "december ", s)
        s = re.sub(r"\b(march|june|september|december) quarter\b", lambda m: {"march": "first", "june": "second", "september": "third", "december": "fourth"}[m[1]] + " quarter", s)
        s = re.sub(r"\bat an? (?:loss|gain|profit)\b", " ", s)
        # "better than expected" is about a forecast, not about the series
        s = re.sub(r"(?:, )?\b(?:(?:[a-z]+ly )?(?:more|less|better|worse|faster|slower|lower|higher|bigger|smaller|weaker|stronger|larger)[- ]than[- ](?:had been )?"
                   r"(?:expected|forecast|predicted|feared|anticipated)\b(?! (?:to|by|in)\b))", " ", s)
        s = re.sub(rf"\b(since|from|and|until|between|on|to|in|by) \d{{1,2}}(?:st|nd|rd|th)? (?:of )?(?={_MONTH})", lambda m: "in " if m[1] == "on" else f"{m[1]} ", s)  # "since 1 January"
        s = re.sub(rf"\bby (?:early |mid[- ]|late |the end of )?(?=(?:{_DATE}),? (?:[a-z]+ ){{1,4}}had\b)", "in ", s)  # "by late November it had dropped"
        s = re.sub(rf"\b(?:early|mid|late)[- ](?={_MONTH})", "", s)
        s = re.sub(rf"\b(?:below|from|than|since|on) (?:its|the|their) (?:peak|high|low|record)(?: (?:recorded|reached|seen|set|hit))? (?:in|of) (?={_MONTH} {_YEAR})", "since ", s)
        s = re.sub(r"\bthan (?:it|they|that) (?:was|were|is|did|does|had|cost|stood)(?: at)? (?=last year|a year|\d+ (?:years|months) ago|twelve months ago)", "than ", s)
        s = re.sub(r"\b(?:in|over|during) the year(?= *[,.]| *$)", "in a year", s)
        s = re.sub(r"\bjump-start\w*|\bcut-price\b|\bstep up\b", " ", s)
        s = re.sub(rf"\blast quarter of (?={_YEAR})", "fourth quarter of ", s)
        s = re.sub(r"\b(more than|less than|fewer than|over|under|almost|nearly|just under|just over|at least|up to|only|just) about (?=\d)", r"\1 ", s)
        s = re.sub(rf"^([^:]*\b(?:in|for) (?:{_WHEN})): (?=(?:about )?{_N})", r"\1 was ", s)  # "Unemployment in June: 4.2%"
        s = re.sub(r"\b(gap|difference|ratio|link|trade) between [a-z' -]{2,40}? and (?:the )?[a-z]+\b", r"\1", s)
        s = re.sub(r"\bwidened(?= )", "rose", re.sub(r"\bnarrowed(?= )|\b(?:slowed|eased|cooled|moderated)(?= by )", "fell", s))
        self.asides = []
        s = re.sub(r",? according to [^,0-9]*(?=,|\.? *$)", self._source, s)
        s = re.sub(r"\(([^()]*)\)", self._aside, s)
        s = re.sub(r"\bhalf a century\b", "50 years", re.sub(r"\ba quarter of a century\b", "25 years", s))
        self.s = re.sub(r"\s+", " ", s)
        self.times = []
        self.now = False  # "last month": the last one in the table, compared with the one before or not

    def _source(self, m):
        self.asides.append(m[0].strip(" ,."))
        return " "

    def _aside(self, m):
        """Text between brackets: "(0.2%)" after an amount is a second amount, and the rest is left out."""
        if re.fullmatch(rf"\s*-?{_N}(?:~[\d.]+~)?(?:%| points)?\s*", m[1]):
            return f" [{m[1].strip()}] "
        if re.fullmatch(r"\s*[a-z]{1,6}\s*", m[1]):  # an abbreviation
            return " "
        self.asides.append(re.sub(r"~[\d.]+~", "", m[1].strip()))
        return " "

    def take(self, pattern, by=" | "):
        """The first match of ``pattern``, which is then taken out of the sentence."""
        m = re.search(pattern, self.s)
        if m:
            self.s = re.sub(r"\s+", " ", self.s[: m.start()] + by + self.s[m.end():])
        return m

    def time(self, pattern, make):
        """Take out a date or a period and leave a mark. ``make`` turns the match into one or two ``_Time``."""
        while True:
            m = re.search(pattern, self.s)
            if not m:
                return
            got = make(m)
            marks = ""
            for x in got if isinstance(got, list) else [got]:
                x.said = m[0].strip()
                marks += f" <{chr(97 + len(self.times))}> "
                self.times.append(x)
            self.s = re.sub(r"\s+(?=[ ,.;])", "", self.s[: m.start()] + marks + self.s[m.end():])
            if len(self.times) > 20:
                raise NotUnderstood("there are too many dates in this sentence. Give one claim at a time")

    def at(self, mark):
        return self.times[ord(mark.strip(" <>,")) - 97] if mark else None

    def has(self, words):
        found = [w for w in re.findall(r"[a-z']+", re.sub(r"<[a-z]>", "", self.s)) if w in words]
        return found[0] if found else None


def _part(s):
    """ "two thirds" as a percentage."""
    many, part = re.split(r"[ -]", s)
    return f"{WORDS[many] * PARTS[part.rstrip('s') if part != 'half' else part]:.0f}~1~%"


def _plain(v):
    return f"{v:.10f}".rstrip("0").rstrip(".") if v < 1e15 else repr(v)


_NUMBER = rf"(?<![\w.\[])-?{_N}(?:~[\d.]+~)?"
_MARK = r"(?:,? ?<[a-z]>)?"


def _value(s):
    """(number, its last digit) of a number, perhaps written as 3~0.1~ for 3.0 million."""
    s = s.strip().rstrip("%")
    if "~" in s:
        v, step, _ = s.split("~")
        return float(v), float(step)
    return float(s), _step(s)


def _words(*lists):
    return "|".join(w for x in lists for w in x)


# ------------------------------------------------------------------------------------------------------------------ one sentence
_JOIN = (r"\b(?:but|while|whereas|although|though|however|despite|respectively|even as|even though|because|amid|thanks to|due to|owing to|driven by|led by|"
         r"fuell?ed by|suggesting|reversing|defying|indicating|marking|compounding|easing|leaving|according to|which|who|when|where)\b")
_SPLIT = re.compile(rf"\s*(?:[;:]|\.(?= )|\s-\s|,?\s*{_JOIN}|,\s(?:as|with|and|or|an?|the|after|before|following|up|down|well|its|their|in|on|from)?\b|"
                    r"\b(?:as(?! (?:of|at|much|many|high|low|large|big|little|a|an|the same)\b)|after|before|following|and|with)\b(?! <))\s*")


def read_claim(text):
    """Turn a sentence such as "Exports have risen by 30% since 2015" into a ``Claim``.

    It understands changes ("up 30%", "doubled", "down by a third", "from 12 to 15", "2% a year since 2010"), flat stretches ("has not risen since
    2010"), records ("the highest since 2008", "the biggest fall on record", "the first rise in three years"), runs ("the fifth quarter of falls in
    a row") and levels ("12.3 in 2020", "one in five"). It stops when something could be meant in more than one way.

    If only one part of a long sentence holds a claim, that part is read, and ``ignored`` lists the rest.
    """
    if not isinstance(text, str) or not text.strip():
        raise NotUnderstood("the claim must be a sentence, such as 'up 30% since 2015'")
    text = text.strip()
    body = re.sub(r"^(?:(?:but|and|so|yet|however|meanwhile|overall|indeed|still|now|also|in fact|in total|nationally|globally|worldwide|yes|well)\b,? )+", "", text, flags=re.I)
    body = re.sub(r",? however(?=[.,]?$)", "", body)
    body = re.sub(r"\b(Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.(?= )", r"\1", body)
    try:
        c = _read(body)
        c.text = text
        return c
    except NotUnderstood as e:
        first = e
    cuts = _parts(body)
    good = []
    for size in range(len(cuts) - 1, 0, -1):  # the longest stretch that can be read
        for i in range(len(cuts) - size + 1):
            a, b = cuts[i][0], cuts[i + size - 1][1]
            if any(a < y and x < b for x, y, _ in good):
                continue
            try:
                good.append((a, b, _read(re.sub(r"^(?:but|and|while|although|though|whereas|as)\b ", "", body[a:b].strip(_EDGE), flags=re.I))))
            except NotUnderstood:
                pass
    if len(good) == 1:
        a, b, c = good[0]
        rest = [x for x in (body[:a].strip(_EDGE), body[b:].strip(_EDGE)) if re.search(r"[a-z]", x, re.I)]
        if all(map(_silent, rest)):
            c.text, c.ignored = text, rest + c.ignored
            return c
        raise NotUnderstood(f"{first}. I can read this part on its own: {_neat(body[a:b])!r}") from None
    if good:
        raise NotUnderstood("I see more than one claim: " + " and ".join(repr(_neat(body[a:b])) for a, b, _ in sorted(good, key=lambda g: g[0])[:3])
                            + ". Give one at a time") from None
    raise first


_EDGE = " ,;:.-\u2013\u2014"


def _neat(part):
    """A part of the sentence without the words that tied it to the rest."""
    words = r"(?:and|with|after|before|following|as|compared|but|while)"
    return re.sub(rf"^(?:{words}\b ?)+|,?(?: {words})+$", "", part.strip(_EDGE), flags=re.I)


def _parts(text):
    """Where the clauses of a sentence begin and end."""
    m = re.match(rf"^(?!.*\bthere\b)(.{{3,90}}?\b{_SAID}\b(?: (?:on|last|this|earlier)(?: [a-z]+){{1,2}}(?= that))?(?: that|:|,)?) (?=\S+ \S+ \S+)", text, re.I)
    begin = m.end() if m and not re.search(r"\d", re.sub(rf"\b{_MONTH} \d{{1,2}}\b", "", m[1], flags=re.I)) else 0
    m = re.search(rf",? (?:the |[a-z]+ ){{0,6}}?{_SAID}\b[^,]*[.]?$", text[begin:], re.I)
    end = begin + m.start() if m and m[0][0] == "," and not re.search(r"\d", m[0]) else len(text)
    marks = [0, begin] if begin else [0]
    low = text.lower()
    if len(low) != len(text):  # a letter that changes its length
        return [(0, len(text))]
    for m in _SPLIT.finditer(low, begin, end):
        word = re.search(r"[a-z].*", m[0])
        at = m.start() + (word.start() if word else len(m[0]))
        if m.end() > m.start() and at > marks[-1] and re.search(r"[a-z0-9]", low[marks[-1]: m.start()]):
            marks.append(at)
    if end < len(text):
        marks.append(end)
    return list(zip(marks, marks[1:] + [len(text)]))


def _silent(p):
    """May this part be left out? Not if it holds a number, a record, a denial or a condition."""
    s = p.lower()
    return not (re.search(r"\d|\bper ?cent\b", s) or re.search(rf"\b(?:{_words(MOST, LEAST, STEEP, GENTLE, PARTS, FOLDS)}|record|halved)s?\b", s) or re.search(_NO, s)
                or re.search(_CONDITION, s) or re.search(_FUTURE, s) or re.search(r"\b(?:adjust\w+|real terms|per (?:person|head|capita)|only|so far|peak\w*|where|ago|earlier|previous)\b", s)
                or re.search(rf"\b(?:{_MONTH}|(?:last|this|next) (?:year|month|quarter|decade))\b", re.sub(r"\bmay\b", "", s)))


def _read(text):
    t, c = _Text(text), Claim(text.strip(), "change")
    if re.search(_FUTURE, t.s):
        raise NotUnderstood("this is about the future, a target or a possibility, and no table can show that")
    m = re.search(_CONDITION, t.s)
    if m:
        raise NotUnderstood(f"{m[0]!r} sets a condition or a group, which I cannot check")
    m = re.search(r"\b(?:improv|worsen|deteriorat|chang)\w+(?= (?:by|to|from) )", t.s)
    if m and not t.has(UP + DOWN):
        raise NotUnderstood(f"{m[0]!r}: is that up or down? Write 'rose by ...' or 'fell by ...'")
    m = re.search(r"(?:\b(?:twice|half)|times|%) (?:as |more )?(?:fast|slow|quick|rapid)\w*|\b(?:more|less) (?:slow|quick|rapid)ly", t.s)
    if m:
        raise NotUnderstood(f"{m[0].strip('% ')!r} compares two speeds. Give one change, such as 'up 3% a year since 2010'")
    m = re.search(r"\b(?:above|below|over|under|than|beat|with|to) (?:the |its |their |a |an )?(?:[\w-]+ ){0,3}(?:averages?|mean|median|norms?|normal|usual|targets?|trend|forecasts?|expect\w+)\b(?! (?:[a-z]+ ){0,2}(?:of|at) )", t.s)
    if m:
        raise NotUnderstood(f"this compares with something else ({m[0]!r}), and a claim about one series over time is all I can check")
    m = re.search(r"\b(?:almost|nearly|close to|near|approaching|just short of|not quite|just (?:above|below|over|under)) (?:at |the |an? |its |their |new )*"
                  rf"(?:record|all-time|\d+-(?:year|month|quarter|decade)|{_words(MOST, LEAST, STEEP)})\b(?! than)", t.s)
    if m and not re.match(r".* (?:more|less|fewer)$", m[0]):
        raise NotUnderstood(f"{m[0].strip()!r} is not a record, and I cannot tell how close is close enough")
    m = re.search(rf"\b(?:{_COUNT}|{'|'.join(o for o in ORDINALS if o != 'first')}|\d+(?:st|nd|rd|th))[- ](?:of the )?(?:{_COUNT} )?(?:{_words(MOST, LEAST, STEEP, GENTLE)})\b(?! than)", t.s)
    if m and not re.search(r" (?:more|less|fewer|most|least)$", m[0]):
        raise NotUnderstood(f"I can check who is first, not a group or a place further down such as {m[0]!r}")
    m = re.search(r"\brecord (?:highs|lows)\b|\bthe (?:[a-z]+ ){0,2}record (?:is|was|stands|remains)\b|\bfrom (?:an? |its |their |the )?(?:record|all-time)\b|\bthe record for\b|\bnear[- ]record\b", t.s)
    if m:
        raise NotUnderstood(f"I cannot tell what {m[0]!r} says here. Write 'a record high in 2002', or 'the highest since 2002'")
    m = re.search(rf"\blast (?:[a-z]+ ){{0,2}}(?:{_words(UP_NOUNS, DOWN_NOUNS)}) was\b|\brevised\b|\b(?:so far|(?:year|month)[- ]to[- ]date)\b|"
                  rf"\b(?:first|last|final|opening) (?:{_COUNT}|few|half) ?(?:years|months|weeks|quarters|days)? (?:of|in) (?!{_DATE}\b(?=.*\bto\b))", t.s)
    if m:
        raise NotUnderstood(f"I cannot turn {m[0].strip()!r} into a date or a change. Write, for example, 'since January 2026'")
    m = re.search(rf"\b(?:{_words(UP, DOWN)}|hit|hits|reached)\b.*\b(?:after|as|while|when|following)\b(?! <).*\b(?:record|{_words(MOST, LEAST)})\b", t.s)
    if m and not re.search(rf"\bas (?:the |a |an )?(?:record|{_words(MOST, LEAST)})\b", t.s):
        raise NotUnderstood("the record seems to belong to something else in this sentence. Give one claim at a time")
    m = re.search(rf"\b(?:average annual|annual average|average yearly|annuali[sz]ed|average annuali[sz]ed) (?:[a-z]+ ){{0,3}}?(?:{_words(UP_NOUNS, DOWN_NOUNS)}|rate|return)s?(?: [a-z]+){{0,3}}? (?:of|at|was|by) "
                  rf"(?:just |only )?(?:{_PLAIN})?{_NUMBER}(?:%| points)", t.s)
    if m:  # "average annual growth of 0.8% over the past decade" is a rate
        t.s = t.s[: m.start()] + re.sub(r"\b(?:average annual|annual average|average yearly|average annuali[sz]ed|annuali[sz]ed) ", "", m[0]) + " a year" + t.s[m.end():]
    m = re.search(r"\bpeak(?:ed|s|ing)?\b", t.s)
    if m:
        raise NotUnderstood(f"what does {m[0]!r} say here? Write 'a record high in 2002', or 'was 900 in 2002'")
    t.s = re.sub(rf"\b({_words(MORE, FEWER)})\b(?=(.*?)\bthan (?:in |at |during )?any (?:other |previous |earlier |single )?(?:year|month|quarter|time|point)\b)",  # "than in any year since 1940"
                 lambda m: "the highest" if m[1] in MORE else "the lowest", t.s, count=1) if re.search(
        r"\bthan (?:in |at |during )?any (?:other |previous |earlier |single )?(?:year|month|quarter|time|point) (?:since|in|on|for)\b", t.s) else t.s
    if re.search(r"\bthe (?:high|low)est\b.*\bthan (?:in |at |during )?any\b", t.s):
        t.s = re.sub(r"\bthan (?:in |at |during )?any (?:other |previous |earlier |single )?(?:year|month|quarter|time|point)\b", "", t.s)
    # "has never been higher", "has not been this high since 2013"
    high = r"(?P<w>high(?:er)?|low(?:er)?|more|fewer|less|long(?:er)?|large(?:r)?|big(?:ger)?|small(?:er)?)\b(?: than)?"
    t.s = re.sub(rf"\b(?:(?:have|has|had|was|were|is|are) ?)?(?P<no>never|not|n't) (?:ever )?(?:been )?(?:so |this |as |that )?{high}(?P<since>.*? (?:since|in|for) )?",
                 lambda m: (f" the {'lowest' if m['w'][:3] in ('low', 'few', 'les', 'sma') else 'highest'}{'' if m['since'] else ' ever '}{m['since'] or ''}"
                            if m["no"] == "never" or m["since"] else m[0]), re.sub(r"n't been\b", " not been", t.s))
    # "fell below 34,000", "topped 34,000", "rose the most since 2010", "has not risen this fast since 2008"
    t.s = re.sub(rf"\b({_words(UP, DOWN)}) (?:back )?(?:(above|past)|below|under) (?={_N})", lambda m: f"{m[1]} to {'more' if m[2] else 'less'} than ", t.s)
    t.s = re.sub(rf"\b(?:topped|exceeded|exceeds|surpassed|passed) (?={_N})(?!.*\bfirst time\b)", "was more than ", t.s)
    t.s = re.sub(rf"\b({_words(UP, DOWN)})(?: by)? the most\b", lambda m: f"had the biggest {'rise' if m[1] in UP else 'fall'}", t.s)
    t.s = re.sub(rf"\b(?:have|has|had)?(?: not|n't| never) ({_words(UP, DOWN)}) (?:so|this|as|that) (?:fast|quickly|much|sharply|steeply|rapidly|far)(?P<s>.*? (?:since|in|for) )?",
                 lambda m: f" had the biggest {'rise' if m[1] in UP else 'fall'}{m['s'] or ' ever '}", t.s)
    m = t.take(rf"\b({_words(MORE, FEWER)})\b(?=.*\bthan (?:ever|at any (?:time|point)))")
    if m:
        t.s = re.sub(r"\bthan (?:ever(?: before)?|at any (?:time|point))", "highest ever" if m[1] in MORE else "lowest ever", t.s)
        t.s = re.sub(r"ever in history|ever (?=since|in \d)", lambda m: m[0].replace("ever ", ""), t.s)
    m = re.search(_JOIN, t.s)
    if m:
        raise NotUnderstood(f"{m[0]!r} joins two claims, or a claim and something else. Give one at a time")
    if re.search(rf"\b(?:before|after|following|and) (?:[a-z]+ )?(?:{_words(UP, DOWN)})\b", t.s) and re.search(rf"\b(?:{_words(UP, DOWN)})\b.*\b(?:before|after|following|and)\b", t.s):
        raise NotUnderstood("I see two changes in this sentence. Give one at a time")
    m = re.search(r"\b(?:straight|consecutive|successive) (?:week|day|time|season|decade|cohort)s?\b|\b(?:week|day|time|season|decade)s? (?:in a row|running)\b", t.s)
    if m:
        raise NotUnderstood(f"I can check runs of years, quarters or months only, not {m[0]!r}")
    _runs(t, c)
    _times(t)
    _records(t, c)
    _firsts(t, c)
    _settle(t, c)
    if re.search(rf"{_N}%?\s?(?:-|to|or)\s?{_N}%", t.s) and not re.search(r"\bfrom\b", t.s):
        raise NotUnderstood("this gives a range of numbers. Test one of them at a time, or write 'at least' or 'up to'")
    _amounts(t, c)
    _directions(t, c)
    m = re.search(r"\b(?:since|between|until|prior to)\b", t.s)
    if m:
        raise NotUnderstood(f"I do not understand the period after {m[0]!r}. Write the year or the month, such as 'since 2015'")
    left = re.findall(r"\d[\d.]*%?|[a-z-]*%", re.sub(r"~[\d.]+~", "", t.s))
    if left:
        raise NotUnderstood(f"I do not know what to do with {left[0].rstrip('.')!r} in this sentence. Give one claim at a time, and leave out "
                            "numbers that are not part of it")
    m = re.search(rf"\b(?!mar(?:ch)?\b|may\b){_MONTH}|\b(?:last|this|previous) (?:year|month|quarter|decade)\b", t.s)
    if m:
        raise NotUnderstood(f"I cannot tell what {m[0]!r} does here. Write 'in {m[0]}' or 'since {m[0]}', and give one claim at a time")
    at = [text.lower().find(x) for x in t.asides]
    c.ignored = [text[i: i + len(x)] if i >= 0 else x for i, x in zip(at, t.asides)]
    return c


# ------------------------------------------------------------------------------------------------------------------ dates and periods
def _back(n, what):
    what = what.rstrip("s")
    return (int(round(n * 10)), "year") if what == "decade" else (int(n), what)


def _times(t):
    m = re.search(r"\b(?:(?:first|second|last|1st|2nd) half|half[- ]year|financial year|fiscal year|tax year|under (?:the )?[a-z]+ (?:government|administration)|"
                  rf"(?:{_QUARTER}|{_MONTH})(?: of| in)? last year|(?:in|over|during|for) the (?:last|past) (?:few|several|couple of|many) (?:years|decades|months|weeks))\b", t.s)
    if m:
        raise NotUnderstood(f"I cannot turn {m[0]!r} into a date. Write the year or the month, such as 'since 2015' or 'since March 2015'")

    def pair(m):
        a, b = _when(m[1]), _when(m[2])
        if a.month and b.month and a.year is None and b.year:  # "between October and November 2026"
            a = replace(a, year=b.year - (a.month >= b.month))
        if a.year and b.year and a.order >= b.order:
            raise NotUnderstood(f"the claim ends in {b}, before it starts in {a}")
        return [_Time("start", a), _Time("in", b)]

    def last(m, k=1):
        n = _count(m["n"]) if m["n"] else 1.0
        return _back(n, m["what"])

    near = r"(?:(?P<least>more than|over|at least|well over)|(?P<most>almost|nearly|just under|close to)|about|around|roughly|just|only)?"

    def window(m):
        return _Time("window", back=last(m), near="least" if m["least"] else "most" if m["most"] else None)

    # the year to June: a year up to a month. Written as "year ending", it is the total or average of twelve months instead
    t.time(rf"\b(?:in|over|for|during) the (?:(?P<n>{_COUNT}) (?P<what>year|month|quarter|decade)s?|(?P<one>year|decade|month)) (?:up )?to (?P<d>{_WHEN})(?<!to the)",
           lambda m: ([_Time("in", _when(f"three months to {m['d']}"))] if m["n"] and m["what"] == "month" and _count(m["n"]) == 3 else
                      [_Time("in", _when(m["d"])), _Time("window", back=_back(_count(m["n"]) if m["n"] else 1, m["what"] or m["one"]))]))
    t.time(rf"\b(?:between|from) ({_WHEN}) (?:and|to|until|till|through) ({_WHEN})\b", pair)
    t.time(rf"\b(?:in the (?:years|period) (?:from )?)?({_YEAR}) ?(?:-|to|until|through) ?({_YEAR})\b", pair)
    # the beginning of the table
    t.time(rf"\bsince (?:the )?(?:our |its |this |these |monthly |quarterly |annual |comparable |current |modern |official |the )*(?:records?|measurements?|data|counting|(?:data )?collection|time series|series|"
           rf"figures) (?:began|begins|started|start|existed?)(?: (?:being )?(?:kept|collected|in|on))?(?: in)?(?: ({_POINT}))?\b", lambda m: _Time("first", _when(m[1]) if m[1] else None))
    t.time(rf"\bsince (?:[a-z]+ ){{1,4}}(?:began|started) (?:to )?(?:collect|collecting|record|recording|keep|keeping|count|counting|measure|measuring|track|tracking|publish|publishing)(?: (?:its|the|this|these))?"
           rf"(?: (?:data|records|figures|numbers|statistics|it|them))?(?: in)?(?: ({_POINT}))?\b", lambda m: _Time("first", _when(m[1]) if m[1] else None))
    t.time(r"\b(?:on record|(?:in|on) (?:recorded |the )?(?:history|series)|of all time|ever(?: recorded| measured| seen)?)\b", lambda m: _Time("first"))
    t.time(r"\bsince (?:the )?(?P<part>early |late |mid[- ])?(?P<d>1[5-9]\d0|20\d0)s\b", _decade)
    t.time(rf"\bsince (?:at least |around |about )?(?P<part>early |late |mid[- ])?({_WHEN})\b(?! rate| figure)", lambda m: _since(m))
    # compared with an earlier date
    than = r"(?:(?:compared|relative) (?:with|to)|versus|vs\.?|against|than|up on|down on|on|from|over|after)"
    year = rf"(?:the )?(?:same|corresponding) (?:month|quarter|period|time|point)(?:,)? (?:in |of |the |a )*(?:{_OLD} year|(?:one )?year (?:ago|earlier|before|previously))"
    t.time(rf"\b(?:{than} |as (?:in |at )?|in )?{year}\b", lambda m: _Time("ref", back=(1, "year")))
    t.time(rf"\b(?:{than} )?(?:it was |they were |there were )?(?:just |only |about )?(?P<n>{_COUNT}|the) (?P<what>{_SPAN})(?:'s)? (?:ago|earlier|before|previously|prior)\b",
           lambda m: _Time("ref", back=_back(1 if m["n"] == "the" else _count(m["n"]), m["what"])))
    t.time(rf"\b{than} (?:it was |they were |(?:that |those )?(?:recorded |seen )?in )?(?:the )?(?P<n>)(?:{_OLD}) (?P<what>year|month|quarter)(?:'s)?\b", lambda m: _Time("ref", back=last(m)))
    t.time(rf"\b(?:{than} )?(?:the )?(?P<n>)(?:previous|prior|preceding) (?P<what>year|month|quarter)(?:'s)?\b", lambda m: _Time("ref", back=last(m)))
    t.time(rf"\b(?:{than} (?:the )?{_OLD} (?:three|3) months)\b", lambda m: _Time("ref", back=(1, "quarter")))
    t.s = re.sub(rf"\b(above|below|over)(?= (?:the |its )?(?:levels? (?:in|of) )?{_WHEN}(?! to ))", lambda m: "lower than" if m[1] == "below" else "higher than", t.s)
    t.time(rf"\b(?:{than}|as(?! of))(?: (?:it|they|that|those|he|she))?(?: (?:was|were|did|had been|is|recorded|seen))?(?: there were)?(?: the)?(?: levels?)?"
           rf"(?: (?:in|of|at|during|back in))? (?P<d>{_WHEN})(?:'s)?(?: levels?| figures?| total)?(?=[ ,.;|<])(?! to )", lambda m: _Time("ref", _when(m["d"])))
    # adverbs
    t.time(r"\b(?:year[- ](?:on|over)[- ]year|yoy|on the year|on an? (?:annual|yearly) basis|annually|(?:at|to) an annual rate of|in annual terms|a year on(?=[,.]| $))", lambda m: _Time("ref", back=(1, "year")))
    t.time(r"\b(?:quarter[- ](?:on|over)[- ]quarter|qoq|on the quarter|on a quarterly basis)\b", lambda m: _Time("ref", back=(1, "quarter")))
    t.time(r"\b(?:month[- ](?:on|over|to)[- ]month|on the month|on a monthly basis)\b", lambda m: _Time("ref", back=(1, "month")))
    # when
    t.time(rf"\b(?:in|by|during|as of|as at|at|throughout) (?:the )?(?P<d>{_WHEN})(?:'s)?(?=[ ,.;|<])(?! (?:levels?|prices)\b)", lambda m: _Time("in", _when(m["d"])))
    t.time(rf"(?:\b(?<=figure )|(?<=total )|(?<=rate )|(?<=number )|(?<=reading )|(?<=data )|(?<=inflation )|(?<=level ))for (?P<d>{_WHEN})\b|"
           rf"\bfor (?P<d2>{_WHEN})(?= ?(?:[,.;|<]|$))", lambda m: _Time("in", _when(m["d"] or m["d2"])))
    t.time(rf"^ (?:the year )?(?P<d>{_YEAR})(?= (?:was|is|saw|had|became|set|brought|ended)\b)", lambda m: _Time("in", _when(m["d"])))
    # how long
    t.time(rf"\b(?:in|over|within|during|for|across) (?:the |its |their |a )?(?:(?:last|past|previous|space of|course of|period of) )*{near} ?(?P<n>{_COUNT}) (?P<what>{_SPAN})(?! (?:to|low|high|old|plan|deal|fixed)\b)\b", window)
    t.time(r"\b(?:in|over|within|during|for|across) (?:the )?(?:(?:last|past|previous|space of|course of) )+(?:the |a )?(?P<n>)(?P<what>year|quarter|month|decade)\b",
           lambda m: _Time("window", back=last(m)))
    t.time(r"\b(?:(?:by|in|during) )?(?:last|this|the past|in a) (?P<n>)(?P<what>year|quarter|month)\b", lambda m: _Time("now", back=last(m)))


def _since(m):
    if m["part"]:
        w = _when(m[2])
        if w.month:
            raise NotUnderstood(f"I cannot turn {m[0]!r} into a date")
        a, b = {"early": (w.year, w.year), "mid": (w.year, w.year), "late": (w.year, w.year)}[m["part"].strip(" -")]
        return _Time("start", Stretch(a, b, f"{m['part'].strip(' -')} {w.year}"))
    return _Time("start", _when(m[2]))


def _decade(m):
    d, part = int(m["d"]), (m["part"] or "").strip(" -")
    a, b = {"early": (0, 3), "mid": (4, 6), "late": (7, 9)}.get(part, (0, 9))
    if d % 100 == 0 and not part:
        raise NotUnderstood(f"is {m['d']}s ten years or a hundred? Name a year")
    return _Time("start", Stretch(d + a, d + b, f"the {part + ' ' if part else ''}{d}s"))


def _settle(t, c):
    """Turn the marks that are left into the start and the end of the claim. Marks next to values were settled with them."""
    _between_values(t, c)
    left = [t.at(m) for m in re.findall(r"<[a-z]>", t.s)]
    t.s = re.sub(r"<[a-z]>", " | ", t.s)
    starts = [x for x in left if x.role in ("start", "ref", "window", "first")]
    ends = [x for x in left if x.role == "in"]
    now = [x for x in left if x.role == "now"]
    if len(ends) > 1 and len({x.when for x in ends}) > 1:
        raise NotUnderstood(f"I see two dates ({ends[0].when} and {ends[1].when}). Give one claim at a time")
    if ends:
        if c.end is not None and c.end != ends[0].when:
            raise NotUnderstood(f"I see two dates ({c.end} and {ends[0].when}). Give one claim at a time")
        c.end = ends[0].when
    if c.kind == "run" and c.back:
        starts = [x for x in starts if not (x.role == "ref" and x.when is None)]
        if starts:
            raise NotUnderstood(f"I see two periods, a run of {c.run} and {starts[0].said!r}. Give one of them")
        return
    units = {x.back for x in starts if x.role == "ref" and x.back}
    if c.kind in ("record", "first") or c.kind == "run":  # "the biggest annual fall since 2008"
        over = {b[1] for b in units if b[0] == 1}
        if over and len(starts) > len(units):
            c.over = c.over or over.pop()
            starts = [x for x in starts if not (x.role == "ref" and x.back)]
    if len(starts) == 2 and {x.role for x in starts} == {"ref", "window"} and starts[0].back == starts[1].back:
        starts = starts[:1]
    if c.start is not None or c.back is not None:
        starts = [None] * (1 if starts else 0) + starts
    if len(starts) > 1:
        said = [x.said for x in starts if x]
        raise NotUnderstood(f"the claim has two starting points ({' and '.join(map(repr, said[:2]))}). Give one of them")
    if starts:
        x = starts[0]
        if x.role == "first":
            c.start, c.began = "first", x.when.year if x.when else None
        elif x.when is not None:
            c.start = x.when
        else:
            c.back = x.back
            if x.near and c.kind not in ("record", "first"):
                raise NotUnderstood(f"{x.said!r} does not say exactly how long. Name the year it starts from")
            if x.near == "most":
                c.back = (max(1, round(0.9 * x.back[0])), x.back[1])
    if now and c.back is None and c.start is None and c.end is None:
        if c.kind in ("record", "first"):
            c.over = c.over or now[0].back[1]
        else:
            c.back, c.open, t.now = now[0].back, now[0].back[1] != "year", True
    elif now and c.kind in ("record", "first", "run") and now[0].back[1] != "year":
        c.over = c.over or now[0].back[1]
    if isinstance(c.start, Stretch) and c.kind not in ("record", "first"):
        raise NotUnderstood(f"{c.start} is not one year. Name the year that the claim starts from")
    if isinstance(c.start, When) and c.end is not None and c.start.order and c.end.order and c.end.order <= c.start.order:
        raise NotUnderstood(f"the claim ends in {c.end}, before it starts in {c.start}")


def _between_values(t, c):
    """from 6.1% in 2013 to 4.2% in 2022; to 4.8% in November from 4.9%; was 4.2%, up from 4.1% a year earlier."""
    if c.kind not in ("change",):
        return
    v, some = rf"(?:{_PLAIN})?(?:just |only |a total of |a high of |a low of |a peak of )?({_NUMBER}%?)", r"(?: (?!(?:to|from|up|down|since|between|than)\b)[a-z'-]+){0,8}?"
    ways = _words(UP, DOWN, MORE, FEWER)
    m = t.take(rf"\bfrom {v}{some}({_MARK})(?:,)? (?:up |down |back )?to {v}{some}({_MARK})")
    if m:
        a, ta, b, tb = m.groups()
        near = m[0][: m.start(3) - m.start()]
    else:
        m = t.take(rf"\b(?:to|at|was|were|is|are|hit|reached|totalled|averaged|had|accounted for|made up|stood at) {v}{some}({_MARK}),?(?: (?P<w>{ways}))?(?: (?:compared (?:with|to)|from|than|on)) {v}{some}({_MARK})")
        if not m:
            return
        b, tb, _, a, ta = m[1], m[2], m["w"], m[4], m[5]
        near = m[0][: m.start(1) - m.start()]
        if m["w"]:
            t.s = t.s.rstrip() + f" {m['w']} "
    if re.fullmatch(r"(?:19|20)\d\d", a) and re.fullmatch(r"(?:19|20)\d\d", b):
        raise NotUnderstood(f"I see more than one period ({a} to {b}). Give one claim at a time")
    if a.endswith("%") != b.endswith("%"):
        raise NotUnderstood(f"{a} and {b} are not the same kind of number")
    c.percent, c.end_bound = a.endswith("%"), _bound(re.split(r"\bto\b", near)[-1])
    (x, sx), (y, sy) = _value(a), _value(b)
    c.values, c.step = (x, y), max(sx, sy) if x and y else min(sx, sy)
    ta, tb = t.at(ta), t.at(tb)
    if ta is not None:
        if ta.role in ("in", "start") or ta.role == "ref" and ta.when is not None:
            c.start = ta.when
        elif ta.back:
            c.back = ta.back
        else:
            raise NotUnderstood(f"I do not understand {ta.said!r} here")
    if tb is not None and tb.role != "in":  # not a date of its own: a period that belongs to the whole
        t.s, tb = t.s.rstrip() + f" <{chr(97 + t.times.index(tb))}> ", None
    if tb is not None:
        c.end = tb.when
    if isinstance(c.start, When) and c.end is not None and c.start.year is None and c.start.month and c.end.year and c.end.month:
        c.start = replace(c.start, year=c.end.year - (c.start.month >= c.end.month))
    if isinstance(c.start, When) and c.end is not None and c.start.order and c.end.order and c.end.order <= c.start.order:
        raise NotUnderstood(f"the claim ends in {c.end}, before it starts in {c.start}")


# ------------------------------------------------------------------------------------------------------------------ records, firsts and runs
_PERIOD = r"(?: (?!(?:and|or|but|with|than|to|by)\b)[a-z'-]+){0,6}?,? <([a-z])>"


def _period_after(t, m):
    """The period that follows a word such as "highest", if there is one."""
    after = re.match(_PERIOD, t.s[m.end():])
    x = t.at(after[1]) if after else None
    if x is not None and x.role in ("in", "now"):  # "the highest in 2023 since ..."
        more = re.match(_PERIOD + _PERIOD.replace("{0,6}", "{0,3}"), t.s[m.end():])
        x = t.at(more[2]) if more else x
    if x is None or x.role not in ("start", "first", "window"):
        before = re.match(r"^ ?(?:[a-z]+ )?<([a-z])>", t.s)  # "Since 2008 it has never been higher"
        x = t.at(before[1]) if before else None
    return x if x is not None and x.role in ("start", "first", "window") else None


def _records(t, c):
    if c.kind == "run":
        m = t.has([w for w in MOST + LEAST if w not in ("most", "least")])
        if m and re.search(rf"\b{m}\b{_PERIOD}", t.s):
            raise NotUnderstood(f"I see a record ({m!r}) and a run of {c.run} in one sentence. Give one claim at a time")
        return
    nouns, ways = _words(UP_NOUNS, DOWN_NOUNS), _words(STEEP, GENTLE)
    m = re.search(rf"\b(?P<sup>{ways})(?: (?:[a-z]+-)*(?:annual|yearly|monthly|quarterly|single|one|year|month|percentage|average|on|overall|net|ever|recorded))*(?: (?P<over>\w+))? (?P<noun>{nouns}|rate|pace)\b(?: of (?:growth|decline|increase))?", t.s)
    if not m:  # "fell by 2.2% last month, the steepest since April"
        said = re.search(rf"\b(?:{_words(UP, DOWN)})(?: [a-z]+)? (?:by )?(?:{_PLAIN})?{_NUMBER}", t.s) or re.search(rf"{_NUMBER}(?:%| points) (?:{nouns})", t.s)
        m = re.search(rf"\b(?P<sup>{ways})(?P<over>)(?P<noun>)(?=(?: one)? <)", t.s) if said else None
    x = _period_after(t, m) if m else None
    if m and x is None and m["noun"] and m["noun"] not in ("rate", "pace") and not re.search(rf"{_NUMBER}(?:%| points)", t.s):
        raise NotUnderstood(f"{m[0]!r} since when? Add 'since 2008', 'in 20 years' or 'on record'")
    if m and x is not None:
        c.kind, c.of, c.gentle, c.word = "record", "change", m["sup"] in GENTLE, m[0].strip()
        c.over = "year" if re.search(r"annual|yearly|year", m[0]) else "quarter" if "quarterly" in m[0] else "month" if "month" in m[0] else None
        c.direction = 1 if m["noun"] in UP_NOUNS else -1 if m["noun"] in DOWN_NOUNS else 0
        one = re.match(r" (?:in|over) (?:a|one|any) (?:single )?(year|quarter|month)\b", t.s[m.end():])
        c.over = one[1] if one else c.over
        t.s = t.s[: m.start()] + " | " + t.s[m.end() + (one.end() if one else 0):]
        return
    m = (re.search(rf"\b(?:{_words(UP, DOWN)})(?: [a-z]+ly)? (?:by )?(?P<cut>(?:an? |the )?(?:new )?record)(?P<noun>)(?: (?:amounts?|margin|rate|pace|numbers?)\b| (?=(?:{_PLAIN})?{_N}))", t.s)
         or re.search(rf"\b(?:{_words(UP, DOWN)}) (?P<cut>at (?:an? |its |their )?record (?:pace|rate|speed))(?P<noun>)\b", t.s)
         or re.search(rf"\b(?P<cut>(?:an? |the )?(?:new )?record) (?:(?:annual|yearly|monthly|quarterly) |{_N}(?:~[\d.]+~)?%? )*(?P<noun>{nouns})\b", t.s))
    if m:  # "rose by a record 12%", "a record fall"
        c.kind, c.of, c.word = "record", "change", m["cut"].strip()
        c.over = "year" if re.search(r"annual|yearly", m[0]) else "quarter" if "quarterly" in m[0] else "month" if "monthly" in m[0] else None
        c.direction = 1 if m["noun"] in UP_NOUNS else -1 if m["noun"] in DOWN_NOUNS else 0
        if not any(x.role in ("start", "window", "first") for x in map(t.at, re.findall(r"<[a-z]>", t.s))):
            c.start = "first"
        t.s = t.s[: m.start("cut")] + re.sub(r"^ (?:amounts?|margin|rate|pace|numbers?)\b", "", t.s[m.end("cut"):])
        return
    m = (t.take(r"\b(?:an? )?(?:new )?(?:record|all-time|\d+-(?:year|month|quarter)|(?:" + _W + r")-(?:year|month|quarter|decade))[- ](highs?|lows?)\b")
         or t.take(r"\b(?:an? )?(?:new )?record (?:levels?|numbers?|amounts?)\b")
         or t.take(rf"\b(?:at |an? |of |with |was |is |new |hit |reached )+record\b(?= (?:{_PLAIN})?\d| (?:[a-z]+ )?<|[.,]? $| \|)") or t.take(r"\brecord(?= \d)"))
    if m:
        c.kind, c.word = "record", m[0].strip()
        c.direction = 1 if "high" in m[0] else -1 if "low" in m[0] else 0
        n = re.search(rf"(\d+|{_W})-(year|month|quarter|decade)", m[0])
        if n:
            c.back = _back(_count(n[1]), n[2])
        c.same_month = any(x.role == "in" and x.said.startswith("for ") and x.when.year is None for x in map(t.at, re.findall(r"<[a-z]>", t.s)))  # "for November"
        if n:
            pass
        elif not re.search(r"<", t.s) or not any(x.role in ("start", "window", "first") for x in map(t.at, re.findall(r"<[a-z]>", t.s))):
            c.start = "first"
        return
    places = [m for m in re.finditer(rf"\b(?:{_words(MOST, LEAST)}|worst|best)\b", t.s)]
    m = next((m for m in places if _period_after(t, m)), None)
    if m is None:
        c.word = places[0][0] if places and places[0][0] not in ("most", "least", "best", "worst") else ""
        return
    word = m[0]
    if re.search(rf"\b(?:{_COUNT}|{'|'.join(ORDINALS)})[- ](?:of the )?{word}\b", t.s):
        raise NotUnderstood(f"I can check who is first, not a group or a place further down such as {re.search(rf'[a-z0-9]+[- ](?:of the )?{word}', t.s)[0]!r}")
    if word in ("most", "least") and not re.search(rf"\b(?:the|at (?:its|their)) {word}\b", t.s):
        return
    if word == "most" and re.search(r"\bmost (?:[a-z]+ly|recent|common|important|of|likely)\b", t.s):
        return
    c.kind, c.word, c.direction = "record", word, 1 if word in MOST else -1 if word in LEAST else 0
    around = t.s[m.start(): m.start() + 60]
    mark = re.match(r"^\w+(?: [a-z]+){0,3} <([a-z])>", around)
    c.same_month = bool(mark and t.at(mark[1]).role == "in" and t.at(mark[1]).said.startswith("for ") and t.at(mark[1]).when.year is None
                        or re.search(rf"^{word} (?:[a-z]+ )*?(?:for (?:that|the|any) (?:month|quarter|period|time of year)|for (?:any |an? )?{_MONTH}|{_MONTH})", around))
    t.s = t.s[: m.start()] + " | " + re.sub(rf"^((?:[a-z]+ )*?)for (?:(?:that|the|any) (?:month|quarter|period|time of year)|(?:any |an? )?{_MONTH})", r"\1", t.s[m.end():].lstrip())


def _firsts(t, c):
    """The first rise since 2019; above 6% for the first time in three years."""
    if c.kind != "change":
        return
    nouns = _words(UP_NOUNS, DOWN_NOUNS)
    m = re.search(rf"\b(?:the |its |their )?first (?:(?P<over>annual|yearly|monthly|quarterly) )?(?:[a-z-]+ )?(?P<noun>{nouns})\b", t.s)
    how = "change"
    if m is None:
        m, how = re.search(r"\b(?:for )?(?:the )?first time\b", t.s), "time"
    if m is None:
        return
    if _period_after(t, m) is None:
        if how != "time" or any(x.role in ("start", "window") for x in map(t.at, re.findall(r"<[a-z]>", t.s))):
            raise NotUnderstood(f"{m[0].strip()!r} since when? Add 'since 2008' or 'in three years'")
        c.start = "first"  # "for the first time": never before
    c.kind, c.word = "first", m[0].strip()
    if how == "change":
        c.direction = 1 if m["noun"] in UP_NOUNS else -1
        c.over = {"annual": "year", "yearly": "year", "monthly": "month", "quarterly": "quarter"}.get(m["over"])
    t.s = t.s[: m.start()] + " | " + t.s[m.end():]


def _runs(t, c):
    n = rf"(?P<n>{_N}(?:st|nd|rd|th)|{'|'.join(ORDINALS)}|{_COUNT})"
    span = r"(?:(?P<adj>annual|yearly|monthly|quarterly) )?(?P<span>year|month|quarter)?s?"
    what = rf"(?P<what>{_words(UP_NOUNS, DOWN_NOUNS)})?"
    m = (t.take(rf"\b(?:for )?(?:an? |the |its |their )?{n} (?:straight |consecutive |successive ){span}(?: of)? ?{what}\b") or
         t.take(rf"\b(?:for )?(?:an? |the |its |their )?{n} {span} ?(?:of )?{what} ?(?:in a row|running|in succession)\b"))
    if m:
        c.kind, c.run = "run", int(re.match(r"\d+", m["n"])[0]) if m["n"][0].isdigit() else int(ORDINALS.get(m["n"]) or WORDS[m["n"]])
        c.over = m["span"] or {"annual": "year", "yearly": "year", "monthly": "month", "quarterly": "quarter"}.get(m["adj"])
        c.back = (c.run, c.over)
        what = m["what"]
        if what:
            c.direction, c.word = (1 if what in UP_NOUNS else -1), what
        if m["span"] == "year" and re.match(r"[ |]*-(?:on|over)-year", t.s[m.start():]):
            raise NotUnderstood("is this a run of years, or of months that are compared with a year before? Write 'for 11 years in a row' or 'for 11 months in a row'")
        if c.run < 2:
            raise NotUnderstood("a run needs at least two years")
        return
    m = re.search(r"\b(?:every|each)(?: single)? (year|month|quarter)(?= since| for| in| from| between| over)\b", t.s)
    if m and re.search(rf"{_NUMBER}(?:%| points)?(?: [a-z-]+){{0,3}} $", t.s[: m.start()]):  # "by 3% each year since 2010"
        return
    if m:
        t.s = t.s[: m.start()] + " | " + t.s[m.end():]
    if m:
        c.kind, c.over = "run", m[1]
        if not re.search(rf"\b(?:(?:since|from|between) (?:the )?{_DATE}|(?:in|over|for|of) (?:the )?(?:last |past )?{_COUNT} {_SPAN})", t.s):
            raise NotUnderstood(f"every {m[1]} since when? Add a year, such as 'every year since 2015'")


# ------------------------------------------------------------------------------------------------------------------ how much
_IS = (r"(?:(?<!peaking )(?<!peaked )(?:was|were|is|are|stood at|stands at|sits at|hit|hits|reached|reaches|totalled|averaged|came to|came in at|(?:remained|remains|stayed|held|holds)(?: \w+)? at|"
       r"unchanged at|steady at|at|has been|amounted to|topped|exceeded|numbered))")


def _bound(s):
    """What "more than" or "almost" before a number means."""
    m = re.search(_HEDGE, s)
    return next((k for k, v in m.groupdict().items() if v), None) if m else None


def _amounts(t, c):
    if c.kind == "run":
        return
    v = rf"({_NUMBER}%?)"
    small = "(?:just |only |a total of |a rate of |a high of |a low of |a peak of )?"
    if c.kind == "change" and c.values is None:  # "there were 558,988 births in 2025, 1.5% fewer than in 2024"; "was 8.7 billion in November, down 1.1 billion"
        m = t.take(rf"\b(?:there )?(?:were|was|are|is|hit|reached|totalled|stood at|at) (?:{_PLAIN})?{small}{v}(?=[^;]*[,|][^;]*(?:\d[\d.~]*(?:%| points)|\b(?:{_words(UP, DOWN)}) (?:by )?(?:{_PLAIN})?\d|"
                   rf"\d (?:{_words(MORE, FEWER)})))")
        if m:
            c.values, c.level_step, c.percent, c.end_bound = (None, _value(m[1])[0]), _value(m[1])[1], m[1].endswith("%"), _bound(m[0])
    lone = re.search(r"(?<![\d.~\[-])(?:19|20)\d\d(?![\d%~\]]|\.\d)(?! (?:people|points|more|fewer|deaths|cases))", t.s)
    if lone:
        raise NotUnderstood(f"I cannot tell what {lone[0]} does here. If it is a year, write 'in {lone[0]}' or 'since {lone[0]}', and give one claim at a time")
    if c.kind == "record" and c.of == "value" or c.kind == "first" and c.word.endswith("time"):  # "at 5.2%, the highest since 2008"; "hits 6% for the first time"
        m = t.take(rf"\b(?P<w>at|of|to|with(?!.{{0,20}}% of)|is|was|were|hit|hits|reached|reaches|passed|topped|exceeded|above|over|below|under)(?: \|)? (?:{_HEDGE})?{small}{v}") or (t.take(rf"(?P<w>)(?<![\d.\[]){v}(?![\d%~]|\.\d| of\b)") if c.kind == "record" else None)
        if m:
            c.level, c.step = _value(m[m.lastindex])
            c.percent = m[m.lastindex].endswith("%")
            if c.kind == "first":
                w = m["w"] + " " + (m.groupdict().get("least") or m.groupdict().get("most") or "")
                c.direction = -1 if re.search(r"below|under|less|lower|fewer", w) else 1 if re.search(r"above|over|topped|exceed|passed|more", w) else 0
        return
    if c.values is None:
        m = t.take(rf"\b(?:from|than the) (?:{_PLAIN})?{small}{v}") if t.has(UP + DOWN + MORE + FEWER) else None
        if m and c.start is None and c.end is not None:  # "a slight increase from 82% in 2024": the year belongs to the start
            raise NotUnderstood(f"{c.end} seems to be the start. Write the end too, such as 'from {m[1]} in {c.end} to ... in ...'")
        if m:
            c.values, c.step, c.percent = (_value(m[1])[0], None), _value(m[1])[1], m[1].endswith("%")
    m = None if c.values else t.take(rf"(?<!up )\bto (?:{_PLAIN})?{small}{v}")
    if m:  # "rose by 30% to 12 million"
        b = _value(m[1])
        c.values, c.level_step, c.percent, c.end_bound = (None, b[0]), b[1], m[1].endswith("%"), _bound(m[0])
        t.take(r"\b(?:a|per) year\b")
    hedge = rf"(?:{_HEDGE})?(?:by )?(?:an average of |on average )?(?:{_HEDGE.replace('?P<least>', '?P<least2>').replace('?P<most>', '?P<most2>').replace('?P<near>', '?P<near2>').replace('?P<about>', '?P<about2>')})?"
    found = None
    for pattern, unit in ((rf"{hedge}(?P<v>{_NUMBER}|(?:a|one)(?= points)) points\b", "points"), (rf"{hedge}(?P<v>{_NUMBER})%", "percent"),
                          (rf"{hedge}(?P<v>{_COUNT})(?:-| )?fold\b", "times"),
                          (rf"{hedge}(?P<v>{_COUNT}) times (?:as (?:many|much|high|large|big)|higher|more|larger|greater|bigger|lower|less|fewer|smaller)\b", "times"),
                          (rf"{hedge}(?P<v>{'|'.join(FOLDS)})\b(?! (?:the|that|those))", "fold"), (rf"{hedge}(?P<v>halved|halving)\b", "halved"),
                          (rf"{hedge}(?:by |a |an |one )*(?P<k>(?:two|three|four)[ -])?(?P<v>{'|'.join(PARTS)})s?\b(?! (?:year|month|time|quarter))", "part")):
        before = t.s
        m = t.take(r"\b" + pattern if unit != "percent" else pattern)
        if m:
            if unit == "part" and re.search(r"\b(?:to|from) (?:just |only |about |around |nearly |almost )?$", before[: m.start()]):
                raise NotUnderstood(f"is {m['v']!r} the size of the change, or what was left? Write it as a percentage")
            if unit in ("percent", "points", "part") and not _belongs(before, m, unit):
                if c.kind == "change" and c.values is None and found is None and _is_level(before, m):
                    t.s = before
                    break
                raise NotUnderstood(f"I cannot tell what {m['v']}{'%' if unit == 'percent' else ''} says here. Put it next to its word, such as 'fell by 10%'")
            if found is not None:
                raise NotUnderstood("I see two amounts in this sentence. Give one claim at a time")
            found = unit, m
    if found is None and c.kind in ("change", "record") and (c.values is None or c.values[0] is None):
        directed, before = t.has(UP + DOWN) or re.search(rf"\b(?:{_words(MORE, FEWER)})\b(?! than \d)", t.s), t.s
        m = t.take(rf"{hedge}(?P<v>{_NUMBER})(?!\d| times\b)") if directed else None
        if m and not _belongs(before, m, "number"):
            if _is_level(before, m) and c.values is None:
                t.s, m = before, None
            else:
                raise NotUnderstood(f"I cannot tell what {m['v'].split('~')[0]} says here. Put it next to its word, such as 'fell by 1,200'")
        found = ("number", m) if m else None
    if found is None:
        if c.values is None and c.kind == "change":
            _level(t, c)
        return
    unit, m = found
    g = m.groupdict()
    c.bound = next((k for k in ("least", "most", "near", "about") if g.get(k) or g.get(k + "2")), None)
    if unit in ("percent", "points", "number"):
        (c.amount, c.step), c.unit = _value(g["v"]) if g["v"][-1] not in "ae" else (1.0, 1.0), unit
        if c.amount < 0:
            c.amount, c.direction, c.word = -c.amount, -1, "minus"
        m = t.take(rf"\[(-?{_N}(?:~[\d.]+~)?)(%| points)?\]")  # "fell by 57,000 (0.2%)"
        if m:
            c.also = (abs(_value(m[1])[0]), {"%": "percent", " points": "points"}.get(m[2], "number"), _value(m[1])[1])
            if c.also[1] == unit:
                raise NotUnderstood("I see two amounts in this sentence. Give one claim at a time")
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
    m = t.take(rf"(?:(?<=\| )|(?<=\| [a-z]{{4}} )|(?<=\| on average ))(?:(?:per|each|every|a) (?:(?P<n>{_COUNT}) )?(?P<what>year|decade|month|quarter)s?|on average (?:each|every|per) (?P<w2>year|decade|month|quarter))\b")
    if m:
        c.every = _back(_count(m["n"]) if m["n"] else 1, m["what"] or m["w2"])
        t.take(r"\b(?:an average of|on average|at an average rate of)\b")
        if c.unit == "times" or c.kind != "change" or c.values:
            raise NotUnderstood("I do not understand this rate per year. Give the change over the whole period")
    elif c.kind == "change" and re.search(r"\b(?:per|each|every|a) (?:year|decade|month|quarter)\b|\bon average\b.*\byear\b", t.s):
        raise NotUnderstood("is this the change in one year, or over the whole period? Write 'by 2% a year since 2010', or leave 'a year' out")


_SMALL = "(?:(?:now|currently|still|already|back|at|just|only|a rate of|a total of|a record) )*"


def _is_level(s, m):
    """Is this number what something was, rather than how much it changed? "stood at 4.2%", "20% of adults smoke"."""
    return bool(re.search(rf"(?:\b{_IS}|^|[,|]) {_SMALL}$", s[: m.start()]) and not re.match(rf",? (?:{_words(UP_NOUNS, DOWN_NOUNS)})\b", s[m.end():]))


def _level(t, c):
    """It was 12.3 in 2020; 20% of adults smoke; more than half of all homes."""
    part = rf"(?:a |an |one )?(?P<k>(?:two|three|four)[ -])?(?P<p>{'|'.join(PARTS)})s?(?= of\b)"
    before = t.s
    m = (t.take(rf"\b(?:{_IS}) {_SMALL}(?:{_HEDGE})?{_SMALL}(?:(?P<v>{_NUMBER}%?)|{part})(?! ?(?:-|to|or) ?\d| years? old)")
         or t.take(rf"^ (?:only |just )?(?:{_HEDGE})?(?:(?P<v>{_NUMBER}%)(?= of\b)|{part})")
         or (t.take(rf"^[ |,]*(?:{_HEDGE})?(?P<v>{_NUMBER}) (?!(?:years?|months?|weeks?|days?|hours?|of)\b)[a-z]+(?: [a-z-]+){{0,6}}(?=[ |.,]*$)") if c.start is None and (c.end is not None or t.now) else None)
         or (t.take(rf"^ (?:\| ?|it was )*(?:{_HEDGE})?(?P<v>{_NUMBER}%?) ?[|. ]*$") if c.start is None and c.back is None else None))
    if not m:
        if re.search(_NUMBER, t.s) and not t.has(UP + DOWN + MORE + FEWER) and c.word not in MOST + LEAST:
            raise NotUnderstood("up, down, or simply that much? Write 'rose by ...', 'fell to ...' or 'was ... in 2020'")
        return
    if t.has([w for w in UP + DOWN if w not in ("growth", "warming", "losses", "loss", "cuts", "cut", "hike", "raise")]):
        t.s = before
        return
    g = m.groupdict()
    if g.get("v"):
        c.level, c.step = _value(g["v"])
        c.percent = g["v"].endswith("%")
    else:
        c.level, c.step, c.percent = (WORDS[g["k"][:-1]] if g["k"] else 1) * PARTS[g["p"]], 1.0, True
    c.bound = next((k for k in ("least", "most", "near", "about") if g.get(k)), None) or (None if g.get("v") else "about")
    flat = re.search(r"\b(?:unchanged|steady|flat|remained|remains|stayed|held|holds)\b", m[0])
    if flat:
        c.kind, c.word, c.direction = "flat", flat[0], 0
        if c.start is None and c.back is None:
            if c.end is None:
                raise NotUnderstood("unchanged since when? Add a period, such as 'since 2015'")
            c.back, c.open = _before(c.end), True
        return
    if c.start is not None or c.back is not None and not c.open and not t.now:
        raise NotUnderstood("up, down, or simply that much? Write 'rose by ...', 'fell to ...' or 'was ... in 2020'")
    c.kind, c.back, c.open, c.word = "level", None, False, ""


def _before(end):
    """The step before a date: the quarter before a quarter, the month before a month."""
    return (1, "year") if not end.month or end.span == 12 else (1, "quarter") if end.span == 3 else (1, "month")


def _belongs(s, m, unit):
    """Does this amount stand next to a word for a change: "rose overall by 6.4%", "a 4% increase", "1,200 fewer cars"?"""
    left, right = re.split(r"[,;()]", s[: m.start()])[-1], re.split(r"[,;()]", s[m.end():])[0]
    left, right = re.sub(r"<[a-z]>", "", left), re.sub(r"<[a-z]>|\[[^]]*\]", "", right)
    stop = {"and", "which", "that", "who", "where", "when", "were", "are", "has", "have", "had", "with", "ill", "at", "was", "is", "of"}
    before, after = re.findall(r"[a-z']+", left), re.findall(r"[a-z']+", right)
    if re.search(rf"\b(?:{_words(UP_NOUNS, DOWN_NOUNS)}) of (?:[a-z]+ ){{0,2}}$", left):  # "a fall of 1.2%"
        return True
    by = "by" in m[0].split()
    far = (6 if by else 2) if unit == "number" else (8 if by else 4)
    for k, w in enumerate(reversed(before)):
        if w in UP + DOWN:
            return True
        if w in stop or k >= far - 1:
            break
    for k, w in enumerate(after[: 2 if unit == "number" else 3]):
        if w in MORE + FEWER or w in UP + DOWN and (k == 0 or unit != "number"):
            return True
        if w in stop or w == "in":
            break
    return False


# ------------------------------------------------------------------------------------------------------------------ up or down
def _directions(t, c):
    if c.kind == "level" or c.kind == "flat":
        if re.search(_NO, t.s):
            raise NotUnderstood("I cannot tell what is denied here. Say it without 'not'")
        return
    flat = t.take(r"\b(?:unchanged|(?:remained |stayed |been |held )?(?:flat|stagnant|the same(?! (?:year|time|period|month|way|age))|stable|steady)|stagnated|no change|not changed|hasn't changed|haven't changed)\b")
    ups, downs = "|".join(UP + MORE), "|".join(DOWN + FEWER)
    no = None if flat else t.take(rf"\b(?:no|not|n't|hasn't|haven't|never|stopped|without)(?: (?:been|any|significant|net|real|further|global))* (?:({ups})|({downs}))\b")
    if flat or no:
        if c.amount is not None or c.kind != "change" or c.values:
            raise NotUnderstood("I cannot tell what is denied here. Say it without 'not'")
        if flat and len(re.findall(r"[a-z]{2,}", t.s)) > 9:
            raise NotUnderstood(f"what stayed the same, and since when? Shorten the claim around {flat[0]!r}")
        c.kind, c.direction, c.word = "flat", 0 if flat else 1 if no[1] else -1, (flat or no)[0].strip()
        if c.start is None and c.back is None:
            if c.end is None:
                raise NotUnderstood("since when? Add a period, such as 'since 2015'")
            c.back, c.open = _before(c.end), True
        return
    if re.search(_NO, t.s):
        raise NotUnderstood("I cannot tell what is denied here. Say it without 'not'")
    if c.kind == "record" and c.of == "value":
        if c.start is None and c.back is None:
            raise NotUnderstood(f"{c.word!r} since when? Add 'since 2008', 'in 20 years' or 'on record'")
        return
    if c.word in MOST + LEAST and c.amount is None and c.values is None:  # a record without a period
        raise NotUnderstood(f"{c.word!r} since when? Add 'since 2008', 'in 20 years' or 'on record'")
    words = re.findall(r"[a-z]+", t.s)
    strong = [(w, 1 if w in UP else -1) for w in words if w in UP or w in DOWN]
    if len({k for _, k in strong}) > 1:  # "economic growth fell"
        strong = [x for x in strong if x[0] != "growth"]
    weak = [(w, 1 if w in MORE else -1) for w in re.findall(r"[a-z]+(?! than \d)", t.s) if w in MORE or w in FEWER]
    other = re.search(r"\bthan (?:the |its |their |in |on |at |for )*([a-z][a-z']*)", t.s)
    if other:
        raise NotUnderstood(f"this compares with something else ({other[0]!r}), and a claim about one series over time is all I can check")
    said = strong or weak
    ways = {k for _, k in said} | ({c.direction} if c.direction else set())
    if len(ways) > 1:
        raise NotUnderstood(f"I see both a rise and a fall ({', '.join(w for w, _ in said)}). Give one claim at a time")
    if ways:
        c.direction = ways.pop()
        c.word = c.word if c.word and c.word not in MOST + LEAST else said[0][0] if said else c.word
    if c.values and c.values[0] is not None and c.values[1] is not None:
        way = (c.values[1] > c.values[0]) - (c.values[1] < c.values[0])
        if c.direction and way and way != c.direction:
            raise NotUnderstood(f"it says {'up' if c.direction > 0 else 'down'}, and {c.values[0]:g} to {c.values[1]:g} goes the other way")
        c.direction = c.direction or way
        _fit_together(c)
    if c.kind == "first" and c.level is None and not strong and c.word.endswith("time"):
        raise NotUnderstood("the first time that what happened? Write 'the first rise since 2008' or 'above 5% for the first time since 2008'")
    if not c.direction:
        if c.kind == "first" and c.level is not None:
            c.direction = 1
        elif c.values and c.values[0] is not None and c.values[0] == c.values[1]:
            c.kind, c.level, c.step = "flat", c.values[1], c.step
            c.values = None
        else:
            raise NotUnderstood("up or down? Add a word such as 'up', 'fell' or 'highest'")
    if c.kind == "record" or c.kind == "first":
        if c.start is None and c.back is None:
            raise NotUnderstood(f"{c.word!r} since when? Add 'since 2008', 'in 20 years' or 'on record'")
        return
    if c.start is None and c.back is None:
        if c.end is None:
            raise NotUnderstood("since when? Add a period, such as 'since 2015' or 'in the last ten years'")
        if not strong and c.word in MORE + FEWER and c.values is None:
            raise NotUnderstood(f"{c.word} than when? Write, for example, '{c.word} than in {c.end.year - 1 if c.end.year else 'June 2020'}'")
        c.back, c.open = _before(c.end), bool(c.end.month)
        if c.end.span == 12:
            c.open = False
    if c.kind == "change" and c.amount is None and c.values is None:
        c.unit = None  # only a direction: "crime is up since 2015"
        _only_direction(t, c)


def _only_direction(t, c):
    """Without a number, "up" and "fall" must be what the sentence is about, not a word in passing."""
    word = c.word if c.word in UP + DOWN + MORE + FEWER else None
    if word is None:
        return
    s = re.sub(r"\s+", " ", t.s)
    m = re.search(rf"\b{word}\b", s)
    after = re.findall(r"[a-z']{2,}", s[m.end():].split("|")[0]) if m else []
    tail = re.findall(r"[a-z']{2,}", s[m.end():].split("|", 1)[1]) if m and "|" in s[m.end():] else []
    if len(after) > 5 or len(tail) > 4 or word in ("lost", "loss", "added", "raise", "raises", "raised", "growing", "falling", "rising") and len(after) > 3:
        raise NotUnderstood(f"is {word!r} the claim? Without a number I need a short sentence, such as 'crime has fallen since 2015'")


def _fit_together(c):
    """Does "up 30%" go with "from 10 to 13"? If not, the sentence was misread or is wrong in itself."""
    a, b = c.values
    if c.amount is None or c.unit == "times" or c.bound in ("least", "most") or a <= 0:
        return
    low, high = (a - c.step / 2, b + c.step / 2), (a + c.step / 2, b - c.step / 2)
    slack = c.step / 2 + (0.1 * c.amount if c.bound else 0) + 1e-9
    percent = sorted(abs(100 * (y / x - 1)) for x, y in (low, high) if x > 0) or [0, math.inf]
    apart = sorted(abs(y - x) for x, y in (low, high))
    if any(lo - slack <= c.amount <= hi + slack for lo, hi in ((percent[0], percent[-1]), (apart[0], apart[-1]))) or c.unit == "number":
        return
    raise NotUnderstood(f"the numbers do not fit together: from {a:g} to {b:g} is {'up' if b > a else 'down'} {abs(100 * (b / a - 1)):.3g}%, or {abs(b - a):.4g}, not {c.amount:g}")
