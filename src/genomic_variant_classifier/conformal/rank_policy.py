"""The one rank authority for every conformal threshold: which order statistic a miscoverage level alpha selects.

Author: Monzia Moodie

WHY THIS EXISTS (set cd, CONFORMAL-RANK-NUMERIC-POLICY-1; owner ruling b90a0592, sections 5 to 7.1)
=====================================================================================================
Every conformal threshold here is the k-th smallest calibration score with k = ceil((n + 1)(1 - alpha)). The
historical implementation evaluated that formula in binary64: int(np.ceil((n + 1) * (1.0 - alpha))). Measured on a grid
of calibration sizes 9, 19, 99 and 999 against every alpha with denominator 10, 20, 100 or 1,000 (3,996 cases), it
selected a HIGHER rank than the exact decimal value in 230 cases and a lower one in none (n = 9 and alpha 0.7: exact 3,
binary64 4). Rationalising the binary64 argument (Fraction(float(alpha))) is not the repair: 547 cases differ. The
rank is therefore computed from a declared, versioned alpha object, and every consumer reports the policy and the rank
it actually used.

THE THREE POLICIES

    decimal-micro-v1     DecimalAlpha: a declared alpha of at most six decimal places, held as an integer number of
                         millionths a, so k = ceil((n + 1)(10**6 - a) / 10**6) in integer arithmetic. The successor.
    exact-rational-v1    DerivedAlpha: an exact rational alpha produced from a declared alpha by an approved allocation
                         rule (a Bonferroni share 0.05 / 3 = 1/60 has no six-place decimal form, and rounding it could
                         raise the familywise error bound); k = ceil((n + 1)(b - a) / b) for alpha = a / b.
    legacy-binary64-v1   LegacyBinary64Alpha: the historical binary64 evaluation, kept bit for bit for the explicit
                         replay of a historical result. Never inferred.

A plain Python float is read through its shortest decimal representation (repr), which is the number the caller wrote
(risk_control._quota reads a deferral fraction the same way), and must have at most six decimal places; otherwise it is
refused, with the two explicit alternatives named. A fractions.Fraction is refused: Fraction(float(x)) carries the
binary64 value, not the declared one, and an exact rational alpha is a derived allocation with a recorded rule.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Union

import numpy as np

__all__ = ["SCALE", "DECIMAL_MICRO_V1", "EXACT_RATIONAL_V1", "LEGACY_BINARY64_V1", "RANK_POLICIES", "DecimalAlpha",
           "DerivedAlpha", "LegacyBinary64Alpha", "Alpha", "as_alpha", "rank"]

SCALE = 1_000_000
DECIMAL_MICRO_V1 = "decimal-micro-v1"
EXACT_RATIONAL_V1 = "exact-rational-v1"
LEGACY_BINARY64_V1 = "legacy-binary64-v1"
RANK_POLICIES = (DECIMAL_MICRO_V1, EXACT_RATIONAL_V1, LEGACY_BINARY64_V1)
_DECIMAL_TEXT = re.compile(r"0\.[0-9]{1,6}", re.ASCII)


@dataclass(frozen=True)
class DecimalAlpha:
    """A declared miscoverage level of at most six decimal places, as an integer number of millionths in (0, 10**6)."""

    micros: int

    def __post_init__(self) -> None:
        if type(self.micros) is not int or not 0 < self.micros < SCALE:
            raise ValueError(f"a decimal alpha is an int number of millionths in (0, {SCALE}); got {self.micros!r}")

    @classmethod
    def parse(cls, text: str) -> "DecimalAlpha":
        """Decimal text '0.' followed by one to six digits, exactly as declared (a command line keeps the text)."""
        if type(text) is not str or _DECIMAL_TEXT.fullmatch(text) is None:
            raise ValueError(f"alpha must be decimal text 0.d to 0.dddddd; got {text!r}")
        return cls(int(text[2:].ljust(6, "0")))

    @classmethod
    def from_float(cls, value: float) -> "DecimalAlpha":
        """The float's shortest decimal representation, which must have at most six decimal places."""
        if type(value) not in (float, np.float64) or not math.isfinite(value):
            raise ValueError(f"a finite float is required; got {value!r}")
        try:
            scaled = Decimal(repr(float(value))) * SCALE
        except InvalidOperation as exc:                       # pragma: no cover - repr of a finite float always parses
            raise ValueError(f"alpha {value!r} has no decimal representation") from exc
        if scaled != scaled.to_integral_value():
            raise ValueError(f"alpha {value!r} has more than six decimal places: declare a DecimalAlpha, a DerivedAlpha "
                             "from an approved allocation, or a LegacyBinary64Alpha for an explicit historical replay")
        return cls(int(scaled))

    @property
    def fraction(self) -> Fraction:
        return Fraction(self.micros, SCALE)

    @property
    def canonical(self) -> str:
        return "0." + f"{self.micros:06d}".rstrip("0")

    @property
    def policy(self) -> str:
        return DECIMAL_MICRO_V1

    def __float__(self) -> float:
        return float(self.fraction)

    def record(self) -> dict:
        return {"rank_policy": DECIMAL_MICRO_V1, "alpha_micros": self.micros, "alpha_text": self.canonical}


@dataclass(frozen=True)
class DerivedAlpha:
    """An exact rational alpha numerator / denominator (reduced, in (0, 1)) and the allocation rule that produced it.

    Construct it through an allocation (bonferroni, share) from a declared DecimalAlpha or another DerivedAlpha; the
    integers are exact, so no allocated error budget is rounded."""

    numerator: int
    denominator: int
    allocation: str

    def __post_init__(self) -> None:
        if type(self.numerator) is not int or type(self.denominator) is not int or self.denominator < 1:
            raise ValueError("a derived alpha is an int numerator over a positive int denominator")
        if math.gcd(self.numerator, self.denominator) != 1:
            raise ValueError("a derived alpha is stored reduced")
        if not 0 < self.numerator < self.denominator:
            raise ValueError("a derived alpha lies in (0, 1)")
        if type(self.allocation) is not str or not self.allocation.strip():
            raise ValueError("a derived alpha records the allocation rule that produced it")

    @classmethod
    def _of(cls, value: Fraction, allocation: str) -> "DerivedAlpha":
        return cls(value.numerator, value.denominator, allocation)

    @classmethod
    def bonferroni(cls, parent: Union[DecimalAlpha, "DerivedAlpha"], family_size: int) -> "DerivedAlpha":
        """parent / family_size, exactly."""
        if type(parent) not in (DecimalAlpha, DerivedAlpha):
            raise TypeError("the parent of an allocation is a DecimalAlpha or a DerivedAlpha")
        if type(family_size) is not int or family_size < 1:
            raise ValueError("a family size is a positive int")
        return cls._of(parent.fraction / family_size, f"bonferroni({_describe(parent)}, m={family_size})")

    @classmethod
    def share(cls, parent: Union[DecimalAlpha, "DerivedAlpha"], weight_numerator: int,
              weight_denominator: int) -> "DerivedAlpha":
        """parent x (weight_numerator / weight_denominator), exactly: one claim's share of a weighted allocation."""
        if type(parent) not in (DecimalAlpha, DerivedAlpha):
            raise TypeError("the parent of an allocation is a DecimalAlpha or a DerivedAlpha")
        if type(weight_numerator) is not int or type(weight_denominator) is not int or not (
                0 < weight_numerator <= weight_denominator):
            raise ValueError("a weight is a positive int fraction no greater than one")
        return cls._of(parent.fraction * Fraction(weight_numerator, weight_denominator),
                       f"share({_describe(parent)}, w={weight_numerator}/{weight_denominator})")

    @property
    def fraction(self) -> Fraction:
        return Fraction(self.numerator, self.denominator)

    @property
    def policy(self) -> str:
        return EXACT_RATIONAL_V1

    def __float__(self) -> float:
        return float(self.fraction)

    def record(self) -> dict:
        return {"rank_policy": EXACT_RATIONAL_V1, "alpha_numerator": self.numerator,
                "alpha_denominator": self.denominator, "allocation": self.allocation}


@dataclass(frozen=True)
class LegacyBinary64Alpha:
    """The historical binary64 evaluation int(np.ceil((n + 1) * (1.0 - alpha))), for an explicit historical replay."""

    value: float

    def __post_init__(self) -> None:
        if type(self.value) is not float or not math.isfinite(self.value) or not 0.0 < self.value < 1.0:
            raise ValueError(f"a legacy alpha is a finite float in (0, 1); got {self.value!r}")

    @property
    def policy(self) -> str:
        return LEGACY_BINARY64_V1

    def __float__(self) -> float:
        return self.value

    def record(self) -> dict:
        return {"rank_policy": LEGACY_BINARY64_V1, "alpha_binary64_hex": self.value.hex(), "alpha_repr": repr(self.value)}


Alpha = Union[DecimalAlpha, DerivedAlpha, LegacyBinary64Alpha]


def _describe(alpha: Alpha) -> str:
    return alpha.canonical if type(alpha) is DecimalAlpha else f"{alpha.numerator}/{alpha.denominator}"


def as_alpha(alpha: Any) -> Alpha:
    """The declared alpha object for any accepted input: a policy object as it is; decimal text through
    DecimalAlpha.parse; a float through its shortest decimal representation (DecimalAlpha.from_float). A bool, an int,
    a Fraction and anything else are refused."""
    if type(alpha) in (DecimalAlpha, DerivedAlpha, LegacyBinary64Alpha):
        return alpha
    if type(alpha) is str:
        return DecimalAlpha.parse(alpha)
    if type(alpha) in (float, np.float64):
        if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must lie in (0, 1); got {alpha!r}")
        return DecimalAlpha.from_float(float(alpha))
    if isinstance(alpha, Fraction):
        raise TypeError("a Fraction is not a qualified alpha origin (Fraction(float) carries the binary64 value); "
                        "use DecimalAlpha for a declared level or DerivedAlpha for an approved allocation")
    raise TypeError(f"alpha must be a float, decimal text, DecimalAlpha, DerivedAlpha or LegacyBinary64Alpha; got "
                    f"{type(alpha).__name__}")


def rank(n: int, alpha: Any) -> int:
    """The 1-indexed order statistic k = ceil((n + 1)(1 - alpha)) under alpha's policy; k > n means no finite threshold
    (the set is universal). n is the number of exchangeable calibration UNITS (observations, or groups for a grouped
    procedure)."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise ValueError(f"the calibration size is a positive int; got {n!r}")
    n = int(n)
    a = as_alpha(alpha)
    if type(a) is LegacyBinary64Alpha:
        return int(np.ceil((n + 1) * (1.0 - a.value)))
    f = a.fraction
    return ((n + 1) * (f.denominator - f.numerator) + f.denominator - 1) // f.denominator
