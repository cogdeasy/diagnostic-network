"""Faithful port of the EHM/MRO 4.2C date primitives (``src/strutl.c``).

The legacy routines are reproduced exactly, quirks included, because a migration is only
defensible if the new analytic agrees with the old one on the same data. Two quirks matter:

* dates are two digit years assumed to be 19xx, so the planning horizon stops at 991231;
* the leap year test is ``(y % 4) == 0 && y != 0``, which treats 1900 correctly as a common
  year but would also treat 2000 as a common year — a latent defect, preserved here so the
  comparison is honest. Fixing it is an engineering decision, not a porting decision.
"""

from __future__ import annotations

MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def is_date(value: str) -> bool:
    """``isdate()``: six digits, month 1-12, day 1-31. No calendar validation."""
    if value is None or len(value) != 6 or not value.isdigit():
        return False
    month = int(value[2:4])
    day = int(value[4:6])
    return 1 <= month <= 12 and 1 <= day <= 31


def _is_leap(year_two_digit: int) -> bool:
    """``(y % 4) == 0 && y != 0`` — see the module docstring."""
    return year_two_digit % 4 == 0 and year_two_digit != 0


def day_number(value: str) -> int:
    """``dtoday()``: days since 01-JAN-1900, or -1 for an invalid date."""
    if not is_date(value):
        return -1
    yy, mm, dd = int(value[:2]), int(value[2:4]), int(value[4:6])
    days = 0
    for year in range(yy):
        days += 366 if _is_leap(year) else 365
    for month in range(mm - 1):
        days += MONTH_DAYS[month]
        if month == 1 and _is_leap(yy):
            days += 1
    return days + dd


def day_diff(start: str, end: str) -> int:
    """``daydif()``: days from ``start`` to ``end``, zero if either date is invalid."""
    a, b = day_number(start), day_number(end)
    if a < 0 or b < 0:
        return 0
    return b - a
