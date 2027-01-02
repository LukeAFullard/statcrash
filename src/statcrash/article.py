"""check_article: the claims of one article or statement, checked one by one, in a short report with the evidence.

It adds no new statistics. Every claim goes through :func:`check_claim`, and its answers are turned into one of a few fixed verdicts
(see ``VERDICTS``). A claim without a table is listed as not checkable, never left out.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .claims import ClaimReport, check_claim
from .claims_report import _often
from .reading import NotUnderstood

SUPPORTED, UNUSUAL_NOT, UNCLEAR, MISLEADING, WRONG, NOT_CHECKABLE = (
    "supported", "supported, not unusual", "supported, unclear whether unusual",
    "supported, but misleading", "not supported", "not checkable",
)

#: The rules, in the order in which they apply. Fixed on purpose: the same report gives the same verdict.
VERDICTS = {
    NOT_CHECKABLE: "There is no table for the claim, it cannot be read with certainty, or the table cannot answer it.",
    WRONG: "The table gives another number than the claim.",
    MISLEADING: "The number is right, but the start decides it, a season or growth elsewhere makes it, or other groups show the same.",
    UNUSUAL_NOT: "The number is right, but a series in which nothing lasting happens often shows a change like this (more than 20% of cases).",
    UNCLEAR: "The number is right, and such a change is neither common nor rare in such a series (5% to 20%), or the series is too short to tell.",
    SUPPORTED: "The number is right, and nothing speaks against the claim.",
}


def _prov_str(x):
    try:
        f = float(x)
        if not isinstance(x, (str, bytes, bool)) and f.is_integer():
            return str(int(f))
    except (TypeError, ValueError):
        pass
    return str(x)


def _as_source(src):
    if src is None or isinstance(src, Source):
        return src
    if isinstance(src, str):
        return Source(src)
    if isinstance(src, dict):
        return Source(**src)
    raise TypeError("source must be a Source, a dict, or a name")


@dataclass
class Source:
    """Where a table comes from. Everything but ``name`` is optional.

    ``provisional`` lists the times (years, for example) in the table that may still change. The report warns when a claim rests on one.
    """

    name: str
    url: str | None = None
    provisional: tuple = ()
    retrieved: str | None = None
    note: str | None = None

    def __post_init__(self):
        raw = ([self.provisional]
               if isinstance(self.provisional, (str, bytes)) or not hasattr(self.provisional, "__iter__")
               else self.provisional)
        self.provisional = tuple(_prov_str(x) for x in raw)

    def line(self):
        out = self.name + (f" ({self.url})" if self.url else "") + (f", retrieved {self.retrieved}" if self.retrieved else "")
        if self.provisional:
            out += f"; provisional: {', '.join(self.provisional)}"
        return out + (f"; {self.note}" if self.note else "")


@dataclass
class Row:
    """One claim of the article: the verdict, the evidence for it, and the full report when there was one."""

    text: str
    verdict: str
    evidence: str
    source: Source | None = None
    warnings: list = field(default_factory=list)
    report: ClaimReport | None = None

    def to_dict(self):
        out = {"claim": self.text, "verdict": self.verdict, "evidence": self.evidence,
               "source": None if self.source is None else vars(self.source) | {"provisional": list(self.source.provisional)},
               "warnings": self.warnings}
        if self.report is not None:
            out["report"] = self.report.to_dict()
        return out


def _verdict(rep):
    """The fixed rules: which verdict does a report of check_claim give?"""
    if rep.number not in ("right", "nearly right"):
        return NOT_CHECKABLE if rep.number == "cannot be checked" else WRONG
    if (rep.start_year in ("decides", "helps") or rep.seasonal or rep.turned
            or (rep.group is not None and rep.group.answer in ("no", "shared"))):
        return MISLEADING
    if rep.group is not None and rep.group.answer in ("perhaps", "too few"):
        return UNCLEAR
    return {"ordinary": UNUSUAL_NOT, "unclear": UNCLEAR, "too few": UNCLEAR}.get(rep.ups_and_downs, SUPPORTED)


def _evidence(rep, d):
    """One or two lines: the table's number, and how often ordinary ups and downs give such a change."""
    if rep.number == "wrong":
        return d["result"]
    bits = [d["fair"] or d["result"]]
    if rep.chance is not None:
        one = "" if rep.one_sided is None else f"; {_often(rep.one_sided)} counting only a change in that direction"
        pick = (f"; {_often(rep.picked)} if the start was picked to suit"
                if rep.ups_and_downs == "unless picked" and rep.picked is not None else "")
        bits.append(
            f"Chance that a series with no lasting change shows one this large: {_often(rep.chance)} (up or down){one}{pick}."
        )
    elif rep.ups_and_downs == "too few":
        bits.append(f"Too few {rep.series.word}s in a row to tell whether ordinary ups and downs could give it.")
    return " ".join(bits)


def _item(x, table, source):
    """A claim may be a sentence, a (sentence, table) pair, or a dict with ``claim`` and optional ``data``, ``source``, ``why`` and check_claim options."""
    if isinstance(x, str):
        return {"claim": x, "data": table, "source": source}
    if isinstance(x, (tuple, list)):
        return {"claim": x[0], "data": x[1] if len(x) > 1 else table, "source": source}
    x = dict(x)
    x.setdefault("data", None if "why" in x else table)  # "data": None or "why" marks no covering table
    x.setdefault("source", source)
    return x


@dataclass
class ArticleReport:
    """The claims of an article, one :class:`Row` each. ``print`` it for the short report; ``.to_dict()`` and ``.save()`` keep it."""

    title: str | None
    rows: list

    @property
    def counts(self):
        out = dict.fromkeys(VERDICTS, 0)
        for r in self.rows:
            out[r.verdict] += 1
        return {k: v for k, v in out.items() if v}

    def notes(self):
        """What to keep in mind, from the sources: claims that rest on provisional figures, and tables without a stated source."""
        out = []
        unsourced = [i + 1 for i, r in enumerate(self.rows) if r.report is not None and r.source is None]
        if unsourced:
            out.append(f"Source not stated for claim{'s' if len(unsourced) > 1 else ''} {', '.join(map(str, unsourced))}: "
                       "nobody can tell whether the table is the right one.")
        if any(r.warnings for r in self.rows):
            out.append("Some claims rest on provisional figures, which can still change; earlier years may be final, so the comparison is not quite like for like.")
        if any(r.verdict == NOT_CHECKABLE for r in self.rows):
            out.append("A claim that is not checkable is neither right nor wrong: the table that would settle it was not given.")
        out.append("This checks each claim against the table it is given. It cannot tell whether the table is the right one, or why anything changed.")
        return out

    def text(self):
        head = "ARTICLE CHECK" + (f": {self.title}" if self.title else "")
        out = [head, "  " + "; ".join(f"{v} {k}" for k, v in self.counts.items()), ""]
        for i, r in enumerate(self.rows, 1):
            out += [f"{i}. \"{r.text}\"", f"   {r.verdict.upper()}"]
            out += [f"   {line}" for line in _wrap(r.evidence)]
            out += [f"   Warning: {line}" if j == 0 else f"     {line}" for w in r.warnings for j, line in enumerate(_wrap(w, 96))]
            out += [f"   {line}" for line in _wrap("Source: " + r.source.line(), 104, "     ")] if r.source else []
            out.append("")
        out += ["KEEP IN MIND"] + [("- " if j == 0 else "  ") + line for n in self.notes() for j, line in enumerate(_wrap(n, 100))]
        return "\n".join(out)

    __str__ = text

    def __repr__(self):
        return self.text()

    def to_dict(self):
        return {"title": self.title, "counts": self.counts, "claims": [r.to_dict() for r in self.rows], "notes": self.notes()}

    def save(self, path):
        """Write the report as text (``.txt``, ``.md``) or data (``.json``)."""
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str) if path.suffix == ".json" else self.text() + "\n", encoding="utf-8")
        return path


def _wrap(text, width=104, indent=""):
    import textwrap

    return textwrap.wrap(text, width, subsequent_indent=indent) or [""]


def check_article(claims, table=None, *, source=None, title=None, seed=0):
    """Check the claims of one article, and give a short report with the evidence.

    >>> import statcrash as sc
    >>> print(sc.check_article(["Road deaths rose by 15% in 2026"], table, source=sc.Source("Ministry of Transport")))   # doctest: +SKIP

    Parameters
    ----------
    claims : a list. Each one is a sentence, a ``(sentence, table)`` pair, or a dict with ``claim`` and optionally ``data``, ``source``, ``why``
        and the options of :func:`check_claim` (``value``, ``time``, ``by``, ``group``, ``how``, ``per``, ``said``). A claim without a table is
        listed as not checkable, with ``why`` as the reason.
    table : the table for every claim that has none of its own. It is used for each sentence you list, so list only claims that it can answer;
        give ``{"claim": ..., "data": None, "why": ...}`` for one that it cannot.
    source : a :class:`Source` (or just its name) for every claim that has none of its own. Optional, but the report says when it is missing.
    title : a heading for the report.
    seed : as for :func:`check_claim`.
    """
    rows = []
    for x in claims:
        it = _item(x, table, source)
        src = _as_source(it["source"])
        text, data = it["claim"], it["data"]
        if data is None:
            rows.append(Row(text, NOT_CHECKABLE, it.get("why") or "No table was given for this claim."))
            continue
        opts = {k: it[k] for k in ("value", "time", "by", "group", "how", "per", "said") if k in it}
        try:
            rep = check_claim(text, data, seed=seed, **opts)
        except (NotUnderstood, ValueError, KeyError) as e:
            rows.append(Row(text, NOT_CHECKABLE, f"It could not be checked: {e}"))
            continue
        d = rep.to_dict()
        row = Row(text, _verdict(rep), _evidence(rep, d), src, report=rep)
        used = [y for y in (src.provisional if src else ()) if y in {str(d.get("start")), str(d.get("end"))}]
        row.warnings = [f"{' and '.join(used)} {'is a provisional figure' if len(used) == 1 else 'are provisional figures'}, which can still change."] if used else []
        rows.append(row)
    return ArticleReport(title, rows)
