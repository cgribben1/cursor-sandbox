"""Pence, quantity, and tolerance arithmetic from the engagement brief.

Money that is an extended amount (line net, VAT, invoice total, variance) is
integer pence. Unit price is a rate and may carry a third decimal (40.048);
it is not forced to a penny. Quantities are three decimal places. Two percent
of a PO net is half-up to the nearest pence, then capped at £25.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_UP

PENCE = Decimal("0.01")
QTY = Decimal("0.001")
CAP_LIMIT_PENCE = 2_500
HEADER_TOLERANCE_PENCE = 1
SUSPECT_PENCE = 1
SUSPECT_DAYS = 7
SLICE_CEILING_PENCE = 2_500_000
CONFIDENCE_MIN = 0.90
MAX_PAGES = 5
MAX_LINES = 20


def to_pence(amount: str) -> int:
    """Half-up to the nearest penny. Accepts a decimal string."""
    quantized = Decimal(str(amount)).quantize(PENCE, rounding=ROUND_HALF_UP)
    return int(quantized * 100)


def format_pence(pence: int) -> str:
    sign = "-" if pence < 0 else ""
    absolute = abs(pence)
    pounds, pennies = divmod(absolute, 100)
    return f"{sign}{pounds}.{pennies:02d}"


def to_qty(value: str) -> Decimal:
    return Decimal(str(value)).quantize(QTY, rounding=ROUND_HALF_UP)


def format_qty(value: Decimal) -> str:
    return f"{value.quantize(QTY, rounding=ROUND_HALF_UP):.3f}"


def to_rate(value: str) -> Decimal:
    """Unit price. Keep up to three decimal places (half-up)."""
    return Decimal(str(value)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)


def cap_pence(po_net_pence: int) -> int:
    """Lesser of 2% of the PO net (half-up) and £25, as pence."""
    base = abs(int(po_net_pence))
    twice = base * 2
    quotient, remainder = divmod(twice, 100)
    if remainder >= 50:
        quotient += 1
    return min(quotient, CAP_LIMIT_PENCE)


def po_net_pence(billed_qty: Decimal, po_unit_price: str) -> int:
    """PO net for the billed quantity, half-up to the nearest penny."""
    extended = (billed_qty * Decimal(str(po_unit_price))).quantize(PENCE, rounding=ROUND_HALF_UP)
    return int(extended * 100)


def fiscal_year(iso_date: str) -> int:
    return date.fromisoformat(iso_date).year


def days_apart(left: str, right: str) -> int:
    return abs((date.fromisoformat(left) - date.fromisoformat(right)).days)


def norm_space(value: str) -> str:
    return " ".join(value.strip().split())
