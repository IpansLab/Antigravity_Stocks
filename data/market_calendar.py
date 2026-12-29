"""
US Equity Market (NYSE / NASDAQ) Trading Calendar & Holiday Utilities.

Zero-dependency, deterministic implementation of standard NYSE/NASDAQ full-day
market closures (including weekend observation rules and NYSE Rule 7.2 for
Saturday New Year's Day), plus trading-day stepping helpers for forecasting and
causal prediction resolution.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import List, Set, Union
from zoneinfo import ZoneInfo

ET_ZONE = ZoneInfo("America/New_York")

# Notable unscheduled full-day US equity exchange closures (e.g., National Days of Mourning)
SPECIAL_MARKET_CLOSURES: Set[date] = {
    date(2018, 12, 5),  # President George H. W. Bush
    date(2025, 1, 9),   # President Jimmy Carter
}


def _easter_sunday(year: int) -> date:
    """Computes Gregorian Easter Sunday using the Meeus/Jones/Butcher algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    """Returns the n-th occurrence (1-indexed) of `weekday` (0=Mon..6=Sun) in (year, month)."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + (n - 1) * 7)


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    """Returns the last occurrence of `weekday` (0=Mon..6=Sun) in (year, month)."""
    if month == 12:
        next_month_first = date(year + 1, 1, 1)
    else:
        next_month_first = date(year, month + 1, 1)
    last_day = next_month_first - timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - timedelta(days=offset)


def _observe_fixed_holiday(d: date) -> date:
    """Standard US exchange observation rule: Saturday -> Friday, Sunday -> Monday."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=64)
def get_us_market_holidays(year: int) -> frozenset[date]:
    """
    Returns the set of full-day NYSE/NASDAQ holiday dates falling in `year`.

    Follows official NYSE/NASDAQ rules:
      - New Year's Day (Jan 1; observed Mon if Sun; NOT observed Fri Dec 31 if Sat per NYSE Rule 7.2)
      - Martin Luther King Jr. Day (3rd Mon of Jan)
      - Presidents' Day / Washington's Birthday (3rd Mon of Feb)
      - Good Friday (2 days before Easter Sunday)
      - Memorial Day (Last Mon of May)
      - Juneteenth National Independence Day (Jun 19, starting 2022)
      - Independence Day (Jul 4)
      - Labor Day (1st Mon of Sep)
      - Thanksgiving Day (4th Thu of Nov)
      - Christmas Day (Dec 25)
    """
    holidays: Set[date] = set()

    # 1. New Year's Day (Jan 1): if Saturday, exchanges do NOT close on Friday Dec 31
    nyd = date(year, 1, 1)
    if nyd.weekday() == 6:
        holidays.add(date(year, 1, 2))
    elif nyd.weekday() < 5:
        holidays.add(nyd)

    # 2. Martin Luther King Jr. Day (3rd Monday in January, observed by NYSE since 1998)
    if year >= 1998:
        holidays.add(_nth_weekday_of_month(year, 1, 0, 3))

    # 3. Presidents' Day (3rd Monday in February)
    holidays.add(_nth_weekday_of_month(year, 2, 0, 3))

    # 4. Good Friday
    holidays.add(_easter_sunday(year) - timedelta(days=2))

    # 5. Memorial Day (last Monday in May)
    holidays.add(_last_weekday_of_month(year, 5, 0))

    # 6. Juneteenth (first observed by NYSE/NASDAQ in 2022)
    if year >= 2022:
        holidays.add(_observe_fixed_holiday(date(year, 6, 19)))

    # 7. Independence Day (July 4)
    holidays.add(_observe_fixed_holiday(date(year, 7, 4)))

    # 8. Labor Day (1st Monday in September)
    holidays.add(_nth_weekday_of_month(year, 9, 0, 1))

    # 9. Thanksgiving Day (4th Thursday in November)
    holidays.add(_nth_weekday_of_month(year, 11, 3, 4))

    # 10. Christmas Day (December 25)
    holidays.add(_observe_fixed_holiday(date(year, 12, 25)))

    # Special one-off closures falling in this year
    for special in SPECIAL_MARKET_CLOSURES:
        if special.year == year:
            holidays.add(special)

    return frozenset(holidays)


def _to_date(value: Union[date, datetime, str]) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def is_us_market_holiday(value: Union[date, datetime, str]) -> bool:
    """Returns True if `value` is a full-day NYSE/NASDAQ market holiday."""
    d = _to_date(value)
    return d in get_us_market_holidays(d.year)


def is_us_trading_day(value: Union[date, datetime, str]) -> bool:
    """Returns True if `value` is a weekday and not a NYSE/NASDAQ full-day holiday."""
    d = _to_date(value)
    if d.weekday() >= 5:
        return False
    return d not in get_us_market_holidays(d.year)


def next_trading_days(
    start_dt_et: datetime | None = None,
    count: int = 5,
    include_today_before_open: bool = True,
) -> List[datetime]:
    """
    Returns the next `count` US equity market trading days (in Eastern Time).
    If `include_today_before_open` is True and `start_dt_et` is before 09:30 ET on a
    valid trading day, today is included as Day 1.
    """
    now_et = start_dt_et.astimezone(ET_ZONE) if start_dt_et is not None else datetime.now(ET_ZONE)
    days: List[datetime] = []
    cur = now_et

    if (
        include_today_before_open
        and is_us_trading_day(cur)
        and (cur.hour * 60 + cur.minute) < (9 * 60 + 30)
    ):
        days.append(cur)

    while len(days) < count:
        cur = cur + timedelta(days=1)
        if is_us_trading_day(cur):
            days.append(cur)
    return days
