"""Row-wise FP32 dot-product contract; no baseline-specific constants."""
from functools import lru_cache
from fractions import Fraction
import math
import struct

CONTRACT = "fp32-dot-gamma-n-plus-1-v1"
MAX_TERMS = 10_000_000


def fp32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _up(value):
    return math.nextafter(value, math.inf)


@lru_cache(maxsize=65536)
def _coefficients(terms):
    if type(terms) is not int or not 1 <= terms <= MAX_TERMS:
        raise ValueError("unsupported row length")
    depth = terms + 1
    g32 = Fraction(depth, (1 << 24) - depth)
    g64 = Fraction(terms, (1 << 53) - terms)
    # S <= computed_S / (1-g64). Products of two finite FP32
    # operands are exactly representable in binary64.
    coefficient = (g32 + g64) / (1 - g64)
    underflow = Fraction(2 * terms, 1 << 149) / (1 - Fraction(depth, 1 << 24))
    return _up(float(coefficient)), _up(float(underflow))


def row_reference(values, vector_values):
    if len(values) != len(vector_values):
        raise ValueError("operand length mismatch")
    terms = len(values)
    if terms > MAX_TERMS:
        raise ValueError("unsupported row length")
    if not all(math.isfinite(v) and fp32(v) == v for v in values):
        raise ValueError("values must be finite FP32")
    if not all(math.isfinite(v) and fp32(v) == v for v in vector_values):
        raise ValueError("vector must be finite FP32")
    products = [float(a) * float(b) for a, b in zip(values, vector_values)]
    reference = math.fsum(products)
    magnitude = math.fsum(abs(p) for p in products)
    if not math.isfinite(reference) or not math.isfinite(magnitude):
        raise ValueError("nonfinite reference")
    if terms == 0:
        return 0.0, 0.0, 0.0
    coefficient, underflow = _coefficients(terms)
    bound = _up(_up(coefficient * magnitude) + underflow)
    return reference, bound, magnitude


def accepts(value, reference, bound):
    if not all(math.isfinite(v) for v in (value, reference, bound)) or bound < 0:
        return False
    try:
        if fp32(value) != value:
            return False
    except (OverflowError, struct.error):
        return False
    # Subtraction can round at the boundary. Comparing its next larger
    # representable value prevents a false acceptance from downward rounding.
    error = abs(value - reference)
    return error == 0.0 or _up(error) <= bound
