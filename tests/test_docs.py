"""Every example in the documentation runs, gives the verdict printed below it, and every link leads somewhere."""
import functools
import re
import shutil
from pathlib import Path

import pytest

import statcrash as sc

pytest.importorskip("pandas")
pytest.importorskip("scipy")
ROOT = Path(__file__).parent.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


def anchors(page):
    heads = re.findall(r"^#+ (.+)$", re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S), flags=re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in heads}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links_lead_somewhere(page):
    for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
        for prefix in ("https://github.com/LukeAFullard/statcrash/blob/main/",
                       "https://raw.githubusercontent.com/LukeAFullard/statcrash/main/"):
            if link.startswith(prefix):
                link = link.removeprefix(prefix)
                break
        if link.startswith("http"):
            continue
        path, _, place = link.partition("#")
        target = (page.parent / path) if path else page
        assert target.exists(), link
        assert not place or place in anchors(target), link


@pytest.mark.parametrize("page", [p for p in PAGES if "```python" in p.read_text(encoding="utf-8")], ids=lambda p: p.name)
def test_examples_run_and_say_what_is_printed(page, monkeypatch, capsys, tmp_path):
    shutil.copytree(ROOT / "examples", tmp_path / "examples")  # some examples write a file
    monkeypatch.chdir(tmp_path)
    check = sc.check_analysis
    monkeypatch.setattr(sc, "check_analysis", lambda *a, **k: check(*a, runs=60 if "by" in k else 300, **k))  # quicker than by default
    monkeypatch.setattr(sc, "check_interval", functools.partial(sc.check_interval, runs=400))
    monkeypatch.setattr(sc, "crash_test", functools.partial(sc.crash_test, sims=6_000, witness=False))
    space, printed = {}, ""
    for kind, block in re.findall(r"```(python|text)\n(.*?)```", page.read_text(encoding="utf-8"), flags=re.S):
        if kind == "python":
            exec(block, space)
            printed += capsys.readouterr().out
        else:
            assert block.splitlines()[0] in printed.splitlines()
