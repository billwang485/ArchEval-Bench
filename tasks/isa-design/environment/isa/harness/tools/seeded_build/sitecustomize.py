"""Seeds the random data of the repository's regression programs when they are built (on PYTHONPATH for
`make sw` and `make riscv-tests` only): several data generators draw without a seed (Python's `random`,
NumPy's global generator, `numpy.random.default_rng()` without a seed), so each build would get other data,
lengths and, for tests with tight tolerances, verdicts. With this, every environment builds the same programs."""
import os
import random

SEED = int(os.environ.get('ISA_REGRESSION_SEED', '20261103'))
random.seed(SEED)
try:
    import numpy as _np
except ImportError:
    _np = None
if _np is not None:
    _np.random.seed(SEED)
    _default_rng = _np.random.default_rng

    def _seeded_default_rng(seed=None, *args, **kwargs):
        return _default_rng(SEED if seed is None else seed, *args, **kwargs)

    _np.random.default_rng = _seeded_default_rng
