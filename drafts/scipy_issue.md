# Draft for the SciPy issue tracker (not posted)

**Title:** BUG: stats.cramervonmises_2samp: asymptotic p-value is far too small with ties and unequal sample sizes

### Describe your issue

With tied values and unequal sample sizes, the asymptotic p-value of `cramervonmises_2samp` can be far too small. With
sizes 100 and 40 and half of the values tied, two samples from the same population give p <= 0.05 essentially every
time. `method='auto'` uses the asymptotic p-value whenever either sample has more than 20 values. The documentation says
the opposite: with ties "the p-value is likely to be conservative".

This is separate from gh-26849 (and its fix, gh-26866), which concerns `method='exact'`.

### Reproducing code example

```python
import numpy as np
from scipy import stats

rng = np.random.default_rng(1)

def draw(n):                                  # the lowest half of the population is recorded as one value
    return np.maximum(rng.normal(size=n), 0)

p = [stats.cramervonmises_2samp(draw(100), draw(40)).pvalue for _ in range(2000)]
print(np.mean(np.array(p) <= 0.05))           # about 1.0; should be about 0.05
```

Share of data sets with p <= 0.05 when both samples come from the same population (2000 each):

| sizes | tied | now | proposed |
|---|---|---|---|
| 100 / 40 | 0% | 6.1% | 6.1% |
| 100 / 40 | 30% | 40.6% | 4.5% |
| 100 / 40 | 50% | 100.0% | 2.1% |
| 100 / 40 | 70% | 100.0% | 0.3% |
| 30 / 10 | 0% | 5.5% | 5.5% |
| 30 / 10 | 30% | 17.0% | 4.9% |
| 30 / 10 | 50% | 77.2% | 1.8% |
| 30 / 10 | 70% | 99.8% | 0.8% |
| 70 / 70 | 0% | 4.9% | 4.9% |
| 70 / 70 | 30% | 5.3% | 4.3% |
| 70 / 70 | 50% | 4.4% | 2.6% |
| 70 / 70 | 70% | 2.8% | 0.5% |

### Cause

`U = n * sum((r_i - i)**2) + m * sum((s_j - j)**2)` and `T = U/(k*N) - (4*k - 1)/(6*N)` are algebraic shortcuts for the
definition `T = k/N**2 * sum((F(z) - G(z))**2)` that hold only without ties. With ties, `r_i` is a midrank but `i` still runs
1, 2, 3, ... inside a tied block, so spurious squared terms are added. They cancel for equal sample sizes and not
otherwise.

### Possible fix

Compute T from its definition, taking each empirical distribution function at the middle of its jump, which is what
midranks correspond to:

```python
F = (np.searchsorted(xa, z, 'right') + np.searchsorted(xa, z, 'left')) / (2*nx)
G = (np.searchsorted(ya, z, 'right') + np.searchsorted(ya, z, 'left')) / (2*ny)
t = nx*ny/N**2 * np.sum((F - G)**2) + 1/(4*N)
```

Without ties this equals the current T (checked to 1e-14), so existing results do not change. With ties it makes the
documented "likely to be conservative" true. Using the plain, right-continuous distribution functions instead also equals
the current T without ties, but still gives 8% to 12% at the 5% level with 30% to 70% tied.

### SciPy/NumPy/Python version

SciPy 1.18.1
