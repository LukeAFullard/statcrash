"""Makes schools.csv: test scores from 20 schools. In every school, half of the classes used a new teaching method.

The scores are made up. The new method adds 16 points in schools 1 to 5 and does nothing in the other 15. Classes differ from
each other, as real classes do. The seed is simply the first one. The effect is large on purpose: with 10 points, no school was
left after allowing for 20 of them, because 10 to 14 classes are few.
"""
from pathlib import Path

import numpy as np

WORKS = range(1, 6)


def make(seed=0):
    rng, rows = np.random.default_rng(seed), []
    for school in range(1, 21):
        k = int(rng.integers(10, 15))
        new, level = rng.permutation(k) < k // 2, 5 * rng.normal(size=k)
        for room in range(k):
            gain = 16 if new[room] and school in WORKS else 0
            score = 60 + gain + level[room] + 11 * rng.normal(size=rng.integers(8, 13))
            rows += [(f"school {school}", f"class {room + 1}", "new" if new[room] else "usual", int(s)) for s in np.clip(np.round(score), 0, 100)]
    return rows


if __name__ == "__main__":
    lines = ["school,classroom,method,score"] + [",".join(map(str, r)) for r in make()]
    Path(__file__).with_name("schools.csv").write_text("\n".join(lines) + "\n")
