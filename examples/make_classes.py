"""Makes classes.csv: test scores of pupils in 16 classes, 8 of which used a new teaching method.

The scores are made up, and the new method does nothing at all. Classes differ from each other, as real classes do.
The seed was chosen so that a plain t-test is fooled, which happens to roughly 4 in 10 tables made this way.
"""
from pathlib import Path

import numpy as np

SEED = 2


def make(seed):
    rng = np.random.default_rng(seed)
    size = rng.integers(18, 29, 16)
    room = np.repeat(np.arange(16), size)
    new = np.isin(np.arange(16), rng.permutation(16)[:8])[room]
    score = np.clip(np.round(62 + 5 * rng.normal(size=16)[room] + 11 * rng.normal(size=len(room))), 0, 100).astype(int)
    return room + 1, np.where(new, "new", "usual"), score


if __name__ == "__main__":
    rows = zip(*make(SEED))
    lines = ["classroom,method,score"] + [f"class {c},{m},{s}" for c, m, s in rows]
    Path(__file__).with_name("classes.csv").write_text("\n".join(lines) + "\n")
