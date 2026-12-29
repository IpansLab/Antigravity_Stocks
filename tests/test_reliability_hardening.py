"""
Reliability hardening test suite for the NVDA Quantitative Terminal.

Covers:
1. US equity market holiday calendar (2022-2028) & 100% match against 5Y NVDA DB history
2. Holiday-aware forecast stepping and fallback guards in NVDAPricePredictor
3. Causal resolution guards, live vol_multiplier/conformal adaptation, and shock-safe
   horizon-specific SGD in AdaptiveCalibrator
4. SQLite duplicate prevention, finite price validation, holiday cleanup, and integrity check
5. Holiday session classification, NaN handling, and fallback flagging in MarketDataFetcher
6. RiskMetrics EWMA + 30-day blended volatility and finite bounded scoring in MultiFactorEngine
"""

from __future__ import annotations

import math
import os
import shutil
import sqlite3
import tempfile
import unittest
from datetime import date, datetime, timedelta
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from data.database import DEFAULT_WEIGHTS, TrackerDatabase
from data.market_calendar import (
    ET_ZONE,
    get_us_market_holidays,
    is_us_market_holiday,
    is_us_trading_day,
    next_trading_days,
)
from data.market_fetcher import MarketDataFetcher
from factors.factor_engine import MultiFactorEngine
from simulator.calibrator import AdaptiveCalibrator, FACTOR_KEYS
from simulator.predictor import NVDAPricePredictor

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "nvda_tracker.db")


def _make_synthetic_daily_df(
    end_date: date = date(2026, 12, 28),
    n_days: int = 60,
    daily_returns: list[float] | None = None,
    base_price: float = 140.0,
    is_fallback: bool = False,
) -> pd.DataFrame:
    """Builds a valid trading-day OHLCV DataFrame ending on `end_date` (no network)."""
    trading_dates: list[date] = []
    cur = end_date
    while len(trading_dates) < n_days:
        if is_us_trading_day(cur):
            trading_dates.append(cur)
        cur -= timedelta(days=1)
    trading_dates.reverse()

    if daily_returns is None:
        rng = np.random.default_rng(42)
        rets = rng.normal(0.0005, 0.018, size=n_days)
    else:
        rets = np.asarray(daily_returns, dtype=float)
        if len(rets) != n_days:
            raise ValueError("daily_returns length must equal n_days")

    closes = np.empty(n_days, dtype=float)
    opens = np.empty(n_days, dtype=float)
    highs = np.empty(n_days, dtype=float)
    lows = np.empty(n_days, dtype=float)
    vols = np.full(n_days, 120_000_000, dtype=float)

    p = base_price
    for i in range(n_days):
        prev_p = p
        p = max(1.0, prev_p * (1.0 + float(rets[i])))
        o = prev_p * (1.0 + 0.4 * float(rets[i]))
        h = max(o, p) * 1.012
        l = min(o, p) * 0.988
        opens[i] = round(o, 4)
        highs[i] = round(h, 4)
        lows[i] = round(l, 4)
        closes[i] = round(p, 4)

    idx = pd.DatetimeIndex(
        [datetime(d.year, d.month, d.day, 16, 0, tzinfo=ET_ZONE) for d in trading_dates]
    )
    df = pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols},
        index=idx,
    )
    df.attrs["is_fallback_data"] = is_fallback
    return df


def _get_unresolved_predictions(db_path: str) -> list[dict]:
    """Queries unresolved live predictions directly from a temporary SQLite DB."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM predictions WHERE is_backtest = 0 AND resolved = 0 ORDER BY id ASC"
        ).fetchall()
    return [dict(r) for r in rows]


class TestMarketCalendar(unittest.TestCase):
    def test_us_market_holidays_2022_to_2028(self):
        """Verifies full NYSE/NASDAQ holiday calendar 2022-2028 including NYSE Rule 7.2 and Jan 9 2025 mourning day."""
        expected = {
            2022: frozenset(
                {
                    # Sat Jan 1, 2022 -> NOT observed Fri Dec 31, 2021 (NYSE Rule 7.2)
                    date(2022, 1, 17),  # MLK
                    date(2022, 2, 21),  # Presidents' Day
                    date(2022, 4, 15),  # Good Friday
                    date(2022, 5, 30),  # Memorial Day
                    date(2022, 6, 20),  # Juneteenth (observed Mon)
                    date(2022, 7, 4),   # Independence Day
                    date(2022, 9, 5),   # Labor Day
                    date(2022, 11, 24), # Thanksgiving
                    date(2022, 12, 26), # Christmas (observed Mon)
                }
            ),
            2023: frozenset(
                {
                    date(2023, 1, 2),   # New Year's (observed Mon)
                    date(2023, 1, 16),  # MLK
                    date(2023, 2, 20),  # Presidents' Day
                    date(2023, 4, 7),   # Good Friday
                    date(2023, 5, 29),  # Memorial Day
                    date(2023, 6, 19),  # Juneteenth
                    date(2023, 7, 4),   # Independence Day
                    date(2023, 9, 4),   # Labor Day
                    date(2023, 11, 23), # Thanksgiving
                    date(2023, 12, 25), # Christmas
                }
            ),
            2024: frozenset(
                {
                    date(2024, 1, 1),   # New Year's
                    date(2024, 1, 15),  # MLK
                    date(2024, 2, 19),  # Presidents' Day
                    date(2024, 3, 29),  # Good Friday
                    date(2024, 5, 27),  # Memorial Day
                    date(2024, 6, 19),  # Juneteenth
                    date(2024, 7, 4),   # Independence Day
                    date(2024, 9, 2),   # Labor Day
                    date(2024, 11, 28), # Thanksgiving
                    date(2024, 12, 25), # Christmas
                }
            ),
            2025: frozenset(
                {
                    date(2025, 1, 1),   # New Year's
                    date(2025, 1, 9),   # President Jimmy Carter National Day of Mourning
                    date(2025, 1, 20),  # MLK
                    date(2025, 2, 17),  # Presidents' Day
                    date(2025, 4, 18),  # Good Friday
                    date(2025, 5, 26),  # Memorial Day
                    date(2025, 6, 19),  # Juneteenth
                    date(2025, 7, 4),   # Independence Day
                    date(2025, 9, 1),   # Labor Day
                    date(2025, 11, 27), # Thanksgiving
                    date(2025, 12, 25), # Christmas
                }
            ),
            2026: frozenset(
                {
                    date(2026, 1, 1),   # New Year's
                    date(2026, 1, 19),  # MLK
                    date(2026, 2, 16),  # Presidents' Day
                    date(2026, 4, 3),   # Good Friday
                    date(2026, 5, 25),  # Memorial Day
                    date(2026, 6, 19),  # Juneteenth
                    date(2026, 7, 3),   # Independence Day (observed Fri)
                    date(2026, 9, 7),   # Labor Day
                    date(2026, 11, 26), # Thanksgiving
                    date(2026, 12, 25), # Christmas
                }
            ),
            2027: frozenset(
                {
                    date(2027, 1, 1),   # New Year's (Fri)
                    date(2027, 1, 18),  # MLK
                    date(2027, 2, 15),  # Presidents' Day
                    date(2027, 3, 26),  # Good Friday
                    date(2027, 5, 31),  # Memorial Day
                    date(2027, 6, 18),  # Juneteenth (observed Fri)
                    date(2027, 7, 5),   # Independence Day (observed Mon)
                    date(2027, 9, 6),   # Labor Day
                    date(2027, 11, 25), # Thanksgiving
                    date(2027, 12, 24), # Christmas (observed Fri)
                }
            ),
            2028: frozenset(
                {
                    # Sat Jan 1, 2028 -> NOT observed Fri Dec 31, 2027 (NYSE Rule 7.2)
                    date(2028, 1, 17),  # MLK
                    date(2028, 2, 21),  # Presidents' Day
                    date(2028, 4, 14),  # Good Friday
                    date(2028, 5, 29),  # Memorial Day
                    date(2028, 6, 19),  # Juneteenth
                    date(2028, 7, 4),   # Independence Day
                    date(2028, 9, 4),   # Labor Day
                    date(2028, 11, 23), # Thanksgiving
                    date(2028, 12, 25), # Christmas
                }
            ),
        }

        for year, exp_set in expected.items():
            actual_set = get_us_market_holidays(year)
            self.assertEqual(actual_set, exp_set, f"Holiday mismatch for {year}")

        # NYSE Rule 7.2 explicit checks: Dec 31 is OPEN when Jan 1 falls on Saturday
        self.assertTrue(is_us_trading_day("2021-12-31"))
        self.assertFalse(is_us_market_holiday("2021-12-31"))
        self.assertFalse(is_us_trading_day("2022-01-01"))
        self.assertTrue(is_us_trading_day("2022-01-03"))

        self.assertTrue(is_us_trading_day("2027-12-31"))
        self.assertFalse(is_us_market_holiday("2027-12-31"))
        self.assertFalse(is_us_trading_day("2028-01-01"))
        self.assertTrue(is_us_trading_day("2028-01-03"))

        # Sunday New Year's observed Monday
        self.assertTrue(is_us_market_holiday("2023-01-02"))
        self.assertFalse(is_us_trading_day("2023-01-02"))

        # President Jimmy Carter National Day of Mourning
        self.assertTrue(is_us_market_holiday("2025-01-09"))
        self.assertFalse(is_us_trading_day("2025-01-09"))

    def test_calendar_100_percent_match_with_historical_db(self):
        """Verifies 100% bidirectional match between market_calendar and historical_daily_prices in nvda_tracker.db."""
        self.assertTrue(os.path.exists(DB_PATH))
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT trade_date FROM historical_daily_prices ORDER BY trade_date ASC"
            ).fetchall()
        finally:
            conn.close()

        db_dates = {date.fromisoformat(r[0]) for r in rows}
        self.assertGreaterEqual(len(db_dates), 1255)

        start_d = min(db_dates)
        end_d = max(db_dates)

        mismatches = []
        cur = start_d
        while cur <= end_d:
            cal_open = is_us_trading_day(cur)
            in_db = cur in db_dates
            if cal_open != in_db:
                mismatches.append((cur.isoformat(), cal_open, in_db))
            cur += timedelta(days=1)

        self.assertEqual(
            mismatches,
            [],
            f"Calendar vs historical_daily_prices mismatches: {mismatches}",
        )


class TestPredictorHardening(unittest.TestCase):
    def test_next_five_trading_days_skips_new_years_2027(self):
        """Verifies predictor._next_five_trading_days skips Fri 2027-01-01 (New Year's Day)."""
        # Tue 2026-12-29 after open -> Wed 12-30, Thu 12-31, (skip Fri 01-01, Sat 01-02, Sun 01-03), Mon 01-04, Tue 01-05, Wed 01-06
        dt_after_open = datetime(2026, 12, 29, 10, 30, tzinfo=ET_ZONE)
        days_after = NVDAPricePredictor._next_five_trading_days(now_et=dt_after_open)
        dates_after = [d.strftime("%Y-%m-%d") for d in days_after]
        self.assertEqual(
            dates_after,
            ["2026-12-30", "2026-12-31", "2027-01-04", "2027-01-05", "2027-01-06"],
        )
        self.assertNotIn("2027-01-01", dates_after)

        # Tue 2026-12-29 before open (08:30 ET) -> includes 12-29 and skips 2027-01-01
        dt_before_open = datetime(2026, 12, 29, 8, 30, tzinfo=ET_ZONE)
        days_before = NVDAPricePredictor._next_five_trading_days(now_et=dt_before_open)
        dates_before = [d.strftime("%Y-%m-%d") for d in days_before]
        self.assertEqual(
            dates_before,
            ["2026-12-29", "2026-12-30", "2026-12-31", "2027-01-04", "2027-01-05"],
        )
        self.assertNotIn("2027-01-01", dates_before)

    def test_run_full_simulation_skips_db_logging_on_fallback(self):
        """Verifies run_full_simulation never writes predictions to SQLite when is_fallback_data=True."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "test.db")
            db = TrackerDatabase(db_path=tmp_db)
            predictor = NVDAPricePredictor(db)
            cal_state = db.get_latest_calibration_state()

            session_info = {
                "current_price": 189.02,
                "last_regular_close": 181.60,
                "active_session": "HOLIDAY_CLOSED",
                "is_fallback_data": True,
            }
            factor_result = {
                "scores": {k: 0.1 for k in FACTOR_KEYS},
                "technicals": {
                    "daily_volatility": 0.025,
                    "atr_14": 4.2,
                    "sma_20": 185.0,
                    "sma_50": 180.0,
                    "support_volume_poc": 182.0,
                    "support_levels": [182.0, 178.0, 172.0],
                    "resistance_levels": [194.0, 198.0, 204.0],
                    "fib_382": 183.0,
                    "fib_618": 179.0,
                },
            }

            sim = predictor.run_full_simulation(
                session_info=session_info,
                factor_result=factor_result,
                calibration_state=cal_state,
                log_to_db=True,
            )
            self.assertIn("one_week_forecast", sim)
            self.assertIn("live_vs_simulated", sim)
            self.assertEqual(len(_get_unresolved_predictions(tmp_db)), 0)


class TestCalibratorHardening(unittest.TestCase):
    def test_can_resolve_prediction_rejects_weekends_and_holidays(self):
        """Verifies _can_resolve_prediction rejects weekends and US market holidays."""
        now_well_after = datetime(2027, 1, 10, 18, 0, tzinfo=ET_ZONE)

        non_trading_dates = [
            "2026-11-26",  # Thanksgiving
            "2026-12-25",  # Christmas
            "2027-01-01",  # New Year's Day
            "2025-01-09",  # Jimmy Carter National Day of Mourning
            "2026-12-26",  # Saturday
            "2026-12-27",  # Sunday
        ]
        for dt_str in non_trading_dates:
            for horizon in ("MARKET_OPEN", "DAILY_CLOSE"):
                self.assertFalse(
                    AdaptiveCalibrator._can_resolve_prediction(dt_str, horizon, now_well_after),
                    f"Should reject non-trading date {dt_str} ({horizon})",
                )

        # Valid trading day timing checks (Mon 2026-12-28)
        at_10am = datetime(2026, 12, 28, 10, 0, tzinfo=ET_ZONE)
        at_430pm = datetime(2026, 12, 28, 16, 30, tzinfo=ET_ZONE)
        self.assertTrue(AdaptiveCalibrator._can_resolve_prediction("2026-12-28", "MARKET_OPEN", at_10am))
        self.assertFalse(AdaptiveCalibrator._can_resolve_prediction("2026-12-28", "DAILY_CLOSE", at_10am))
        self.assertTrue(AdaptiveCalibrator._can_resolve_prediction("2026-12-28", "DAILY_CLOSE", at_430pm))

    def test_fine_tune_refuses_fallback_or_non_finite_prices(self):
        """Verifies fine_tune_with_live_price refuses to resolve/calibrate on fallback data or non-finite prices."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "test.db")
            db = TrackerDatabase(db_path=tmp_db)
            calibrator = AdaptiveCalibrator(db)

            daily_df = _make_synthetic_daily_df(end_date=date(2026, 12, 28), n_days=40)
            target_date = "2026-12-28"
            db.log_prediction(
                created_at="2026-12-24T21:00:00+00:00",
                target_date=target_date,
                horizon_type="DAILY_CLOSE",
                horizon_days=1.0,
                base_price=140.0,
                predicted_price=141.0,
                low_68=138.0,
                high_68=144.0,
                low_95=135.0,
                high_95=147.0,
                factor_scores={k: 0.2 for k in FACTOR_KEYS},
                weights_used=dict(DEFAULT_WEIGHTS),
                is_backtest=False,
            )

            factors = {k: 0.2 for k in FACTOR_KEYS}
            state_before = db.get_latest_calibration_state()

            # 1. Explicit is_fallback_data=True
            res1 = calibrator.fine_tune_with_live_price(
                current_price=142.0,
                current_factors=factors,
                daily_df=daily_df,
                is_fallback_data=True,
            )
            self.assertEqual(len(_get_unresolved_predictions(tmp_db)), 1)
            self.assertEqual(res1["samples_evaluated"], state_before["samples_evaluated"])

            # 2. daily_df.attrs["is_fallback_data"] = True
            fallback_df = daily_df.copy()
            fallback_df.attrs["is_fallback_data"] = True
            calibrator.fine_tune_with_live_price(
                current_price=142.0,
                current_factors=factors,
                daily_df=fallback_df,
                is_fallback_data=False,
            )
            self.assertEqual(len(_get_unresolved_predictions(tmp_db)), 1)

            # 3. Non-finite / non-positive prices
            for bad_price in (float("nan"), float("inf"), float("-inf"), 0.0, -50.0):
                calibrator.fine_tune_with_live_price(
                    current_price=bad_price,
                    current_factors=factors,
                    daily_df=daily_df,
                    is_fallback_data=False,
                )
                self.assertEqual(
                    len(_get_unresolved_predictions(tmp_db)),
                    1,
                    f"Should refuse calibration for current_price={bad_price}",
                )

            # 4. Empty daily_df
            calibrator.fine_tune_with_live_price(
                current_price=142.0,
                current_factors=factors,
                daily_df=pd.DataFrame(),
                is_fallback_data=False,
            )
            self.assertEqual(len(_get_unresolved_predictions(tmp_db)), 1)

    def test_fine_tune_refuses_past_date_missing_from_daily_df(self):
        """Verifies fine_tune_with_live_price never resolves a missing past date using today's current_price."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "test.db")
            db = TrackerDatabase(db_path=tmp_db)
            calibrator = AdaptiveCalibrator(db)

            # Build daily_df ending on 2026-12-22, omitting 2026-12-23 and 2026-12-24
            daily_df = _make_synthetic_daily_df(end_date=date(2026, 12, 22), n_days=40)

            db.log_prediction(
                created_at="2026-12-22T21:00:00+00:00",
                target_date="2026-12-23",
                horizon_type="DAILY_CLOSE",
                horizon_days=1.0,
                base_price=140.0,
                predicted_price=141.0,
                low_68=138.0,
                high_68=144.0,
                low_95=135.0,
                high_95=147.0,
                factor_scores={k: 0.1 for k in FACTOR_KEYS},
                weights_used=dict(DEFAULT_WEIGHTS),
                is_backtest=False,
            )

            calibrator.fine_tune_with_live_price(
                current_price=999.0,
                current_factors={k: 0.1 for k in FACTOR_KEYS},
                daily_df=daily_df,
                is_fallback_data=False,
            )

            unresolved = _get_unresolved_predictions(tmp_db)
            self.assertEqual(len(unresolved), 1)
            self.assertEqual(unresolved[0]["target_date"], "2026-12-23")

    def test_fine_tune_adapts_vol_multiplier_and_conformal_quantiles(self):
        """Verifies vol_multiplier, q68_conformal, and q95_conformal adapt properly on under- and over-coverage."""
        daily_df = _make_synthetic_daily_df(end_date=date(2026, 12, 28), n_days=60)
        trading_dates = [pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in daily_df.index]

        # --- Case A: Under-coverage (< 64%) -> vol_multiplier increases, q68/q95 stay bounded and q95 > q68 ---
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "under.db")
            db = TrackerDatabase(db_path=tmp_db)
            calibrator = AdaptiveCalibrator(db)

            # Seed starting calibration state with moderate vol_mult and narrow conformal quantiles
            db.save_calibration_state(
                step_type="SEED",
                weights=dict(DEFAULT_WEIGHTS),
                bias_drift=0.0,
                vol_multiplier=1.00,
                learning_rate=0.04,
                rolling_mae=2.0,
                rolling_mape=1.5,
                directional_accuracy=55.0,
                baseline_mae=2.2,
                samples_evaluated=50,
                notes="seed under-coverage test",
                q68_conformal=0.95,
                q95_conformal=1.90,
            )

            # Seed 20 already-resolved DAILY_CLOSE predictions where 85% miss the 68% band (cov = 15% < 64%)
            for idx in range(20):
                dt_str = trading_dates[-(22 - idx)]
                base_p = 140.0
                pred_p = 140.0
                # Narrow 68% band (±2%) vs large actual move (±5.5%) on 17 of 20 days
                actual_p = 140.0 * (1.055 if idx % 2 == 0 else 0.945) if idx < 17 else 140.5
                db.log_prediction(
                    created_at=f"{dt_str}T12:00:00+00:00",
                    target_date=dt_str,
                    horizon_type="DAILY_CLOSE",
                    horizon_days=1.0,
                    base_price=base_p,
                    predicted_price=pred_p,
                    low_68=pred_p * math.exp(-0.95 * 0.02),
                    high_68=pred_p * math.exp(+0.95 * 0.02),
                    low_95=pred_p * math.exp(-1.90 * 0.02),
                    high_95=pred_p * math.exp(+1.90 * 0.02),
                    factor_scores={k: 0.1 for k in FACTOR_KEYS},
                    weights_used=dict(DEFAULT_WEIGHTS),
                    actual_price=actual_p,
                    is_backtest=False,
                    calibrated=True,
                )

            # Add 1 newly resolvable prediction for the last date in daily_df
            last_dt = trading_dates[-1]
            last_close = float(daily_df["Close"].iloc[-1])
            db.log_prediction(
                created_at=f"{trading_dates[-2]}T21:00:00+00:00",
                target_date=last_dt,
                horizon_type="DAILY_CLOSE",
                horizon_days=1.0,
                base_price=last_close * 0.97,
                predicted_price=last_close * 0.96,
                low_68=last_close * 0.94,
                high_68=last_close * 0.98,
                low_95=last_close * 0.92,
                high_95=last_close * 0.99,
                factor_scores={k: 0.15 for k in FACTOR_KEYS},
                weights_used=dict(DEFAULT_WEIGHTS),
                is_backtest=False,
            )

            updated_under = calibrator.fine_tune_with_live_price(
                current_price=last_close,
                current_factors={k: 0.15 for k in FACTOR_KEYS},
                daily_df=daily_df,
                is_fallback_data=False,
            )

            self.assertGreater(updated_under["vol_multiplier"], 1.00)
            self.assertLessEqual(updated_under["vol_multiplier"], 1.35)
            self.assertGreater(updated_under["q68_conformal"], 0.95)
            self.assertGreaterEqual(updated_under["q68_conformal"], 0.90)
            self.assertLessEqual(updated_under["q68_conformal"], 1.30)
            self.assertGreaterEqual(updated_under["q95_conformal"], 1.85)
            self.assertLessEqual(updated_under["q95_conformal"], 2.40)
            self.assertGreaterEqual(
                updated_under["q95_conformal"],
                updated_under["q68_conformal"] + 0.40 - 1e-6,
            )

        # --- Case B: Over-coverage (> 73%) -> vol_multiplier decreases, q68/q95 tighten within bounds ---
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "over.db")
            db = TrackerDatabase(db_path=tmp_db)
            calibrator = AdaptiveCalibrator(db)

            db.save_calibration_state(
                step_type="SEED",
                weights=dict(DEFAULT_WEIGHTS),
                bias_drift=0.0,
                vol_multiplier=1.18,
                learning_rate=0.04,
                rolling_mae=1.0,
                rolling_mape=0.7,
                directional_accuracy=60.0,
                baseline_mae=1.5,
                samples_evaluated=50,
                notes="seed over-coverage test",
                q68_conformal=1.22,
                q95_conformal=2.25,
            )

            # Seed 20 already-resolved DAILY_CLOSE predictions where 100% fall tightly inside 68% band
            for idx in range(20):
                dt_str = trading_dates[-(22 - idx)]
                pred_p = 140.0
                actual_p = 140.0 * (1.003 if idx % 2 == 0 else 0.997)
                db.log_prediction(
                    created_at=f"{dt_str}T12:00:00+00:00",
                    target_date=dt_str,
                    horizon_type="DAILY_CLOSE",
                    horizon_days=1.0,
                    base_price=140.0,
                    predicted_price=pred_p,
                    low_68=pred_p * math.exp(-1.22 * 0.03),
                    high_68=pred_p * math.exp(+1.22 * 0.03),
                    low_95=pred_p * math.exp(-2.25 * 0.03),
                    high_95=pred_p * math.exp(+2.25 * 0.03),
                    factor_scores={k: 0.1 for k in FACTOR_KEYS},
                    weights_used=dict(DEFAULT_WEIGHTS),
                    actual_price=actual_p,
                    is_backtest=False,
                    calibrated=True,
                )

            last_dt = trading_dates[-1]
            last_close = float(daily_df["Close"].iloc[-1])
            db.log_prediction(
                created_at=f"{trading_dates[-2]}T21:00:00+00:00",
                target_date=last_dt,
                horizon_type="DAILY_CLOSE",
                horizon_days=1.0,
                base_price=last_close,
                predicted_price=last_close * 1.001,
                low_68=last_close * 0.96,
                high_68=last_close * 1.04,
                low_95=last_close * 0.92,
                high_95=last_close * 1.08,
                factor_scores={k: 0.1 for k in FACTOR_KEYS},
                weights_used=dict(DEFAULT_WEIGHTS),
                is_backtest=False,
            )

            updated_over = calibrator.fine_tune_with_live_price(
                current_price=last_close,
                current_factors={k: 0.1 for k in FACTOR_KEYS},
                daily_df=daily_df,
                is_fallback_data=False,
            )

            self.assertLess(updated_over["vol_multiplier"], 1.18)
            self.assertGreaterEqual(updated_over["vol_multiplier"], 0.80)
            self.assertLess(updated_over["q68_conformal"], 1.22)
            self.assertGreaterEqual(updated_over["q68_conformal"], 0.90)
            self.assertLess(updated_over["q95_conformal"], 2.25)
            self.assertGreaterEqual(updated_over["q95_conformal"], 1.85)
            self.assertGreaterEqual(
                updated_over["q95_conformal"],
                updated_over["q68_conformal"] + 0.40 - 1e-6,
            )

    def test_fine_tune_horizon_sensitivity_and_shock_stability(self):
        """Verifies MARKET_OPEN uses lower sensitivity than DAILY_CLOSE and extreme shocks don't explode weights/bias."""
        daily_df = _make_synthetic_daily_df(end_date=date(2026, 12, 28), n_days=45)
        last_dt = pd.Timestamp(daily_df.index[-1]).strftime("%Y-%m-%d")
        prev_dt = pd.Timestamp(daily_df.index[-2]).strftime("%Y-%m-%d")
        # Make Open and Close identical on the final bar so residual is identical for both horizons
        daily_df.iloc[-1, daily_df.columns.get_loc("Open")] = 150.0
        daily_df.iloc[-1, daily_df.columns.get_loc("Close")] = 150.0
        daily_df.iloc[-1, daily_df.columns.get_loc("High")] = 152.0
        daily_df.iloc[-1, daily_df.columns.get_loc("Low")] = 148.0

        f_vec = {
            "whale_institutional": 0.8,
            "overnight_premarket": 0.6,
            "sector_peers": 0.4,
            "macro_regime": -0.2,
            "technical_sentiment": -0.5,
        }

        def run_single_horizon(horizon: str, pred_price: float, base_price: float) -> dict:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_db = os.path.join(tmp_dir, f"{horizon}.db")
                db = TrackerDatabase(db_path=tmp_db)
                calibrator = AdaptiveCalibrator(db)
                db.log_prediction(
                    created_at=f"{prev_dt}T21:00:00+00:00",
                    target_date=last_dt,
                    horizon_type=horizon,
                    horizon_days=0.5 if horizon == "MARKET_OPEN" else 1.0,
                    base_price=base_price,
                    predicted_price=pred_price,
                    low_68=pred_price * 0.98,
                    high_68=pred_price * 1.02,
                    low_95=pred_price * 0.95,
                    high_95=pred_price * 1.05,
                    factor_scores=f_vec,
                    weights_used=dict(DEFAULT_WEIGHTS),
                    is_backtest=False,
                )
                return calibrator.fine_tune_with_live_price(
                    current_price=150.0,
                    current_factors=f_vec,
                    daily_df=daily_df,
                    day_open=150.0,
                    is_fallback_data=False,
                )

        # Moderate +3% error (base=145, pred=145.65, actual=150.0)
        res_open = run_single_horizon("MARKET_OPEN", pred_price=145.65, base_price=145.0)
        res_close = run_single_horizon("DAILY_CLOSE", pred_price=145.65, base_price=145.0)

        self.assertGreater(abs(res_close["bias_drift"]), abs(res_open["bias_drift"]))
        w_delta_open = sum(abs(res_open["weights"][k] - DEFAULT_WEIGHTS[k]) for k in FACTOR_KEYS)
        w_delta_close = sum(abs(res_close["weights"][k] - DEFAULT_WEIGHTS[k]) for k in FACTOR_KEYS)
        self.assertGreater(w_delta_close, w_delta_open)

        # Extreme +50% shock return (base=100, pred=100, actual=150) -> bounded & stable
        res_shock = run_single_horizon("DAILY_CLOSE", pred_price=100.0, base_price=100.0)
        self.assertLessEqual(abs(res_shock["bias_drift"]), 0.0035 + 1e-9)
        self.assertAlmostEqual(sum(res_shock["weights"].values()), 1.0, places=3)
        for k in FACTOR_KEYS:
            w = res_shock["weights"][k]
            self.assertTrue(math.isfinite(w))
            self.assertGreaterEqual(w, 0.04)
            self.assertLessEqual(w, 0.50)


class TestDatabaseHardening(unittest.TestCase):
    def test_prevent_duplicate_live_prediction_when_resolved_exists(self):
        """Verifies log_prediction prevents duplicates when a resolved live prediction already exists."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "test.db")
            db = TrackerDatabase(db_path=tmp_db)

            # 1. Insert unresolved live prediction
            pred_id_1 = db.log_prediction(
                created_at="2026-12-28T13:00:00+00:00",
                target_date="2026-12-28",
                horizon_type="DAILY_CLOSE",
                horizon_days=1.0,
                base_price=140.0,
                predicted_price=141.5,
                low_68=138.0,
                high_68=145.0,
                low_95=135.0,
                high_95=148.0,
                factor_scores={k: 0.1 for k in FACTOR_KEYS},
                weights_used=dict(DEFAULT_WEIGHTS),
                is_backtest=False,
            )
            self.assertGreater(pred_id_1, 0)

            # 2. Updating unresolved live prediction updates in-place (same id)
            pred_id_updated = db.log_prediction(
                created_at="2026-12-28T14:00:00+00:00",
                target_date="2026-12-28",
                horizon_type="DAILY_CLOSE",
                horizon_days=1.0,
                base_price=140.0,
                predicted_price=142.0,
                low_68=138.5,
                high_68=145.5,
                low_95=135.5,
                high_95=148.5,
                factor_scores={k: 0.2 for k in FACTOR_KEYS},
                weights_used=dict(DEFAULT_WEIGHTS),
                is_backtest=False,
            )
            self.assertEqual(pred_id_updated, pred_id_1)

            # 3. Resolve it
            db.resolve_prediction(pred_id_1, actual_price=141.85)

            # 4. Logging again for same (target_date, horizon_type) must NOT create a duplicate
            pred_id_dup = db.log_prediction(
                created_at="2026-12-28T22:00:00+00:00",
                target_date="2026-12-28",
                horizon_type="DAILY_CLOSE",
                horizon_days=1.0,
                base_price=141.85,
                predicted_price=143.0,
                low_68=139.0,
                high_68=147.0,
                low_95=136.0,
                high_95=150.0,
                factor_scores={k: 0.3 for k in FACTOR_KEYS},
                weights_used=dict(DEFAULT_WEIGHTS),
                is_backtest=False,
            )
            self.assertEqual(pred_id_dup, pred_id_1)

            with sqlite3.connect(tmp_db) as conn:
                rows = conn.execute(
                    "SELECT id, predicted_price, actual_price, resolved FROM predictions WHERE target_date='2026-12-28' AND horizon_type='DAILY_CLOSE'"
                ).fetchall()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][0], pred_id_1)
            self.assertAlmostEqual(rows[0][1], 142.0, places=4)
            self.assertAlmostEqual(rows[0][2], 141.85, places=4)
            self.assertEqual(rows[0][3], 1)

    def test_rejects_nan_inf_and_non_positive_prices(self):
        """Verifies log_prediction, resolve_prediction, and save_price_snapshot reject NaN/Inf/<=0 prices."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "test.db")
            db = TrackerDatabase(db_path=tmp_db)

            # Invalid log_prediction cases
            with self.assertLogs("data.database", level="WARNING"):
                for bad_val in (float("nan"), float("inf"), float("-inf"), 0.0, -10.0):
                    pid = db.log_prediction(
                        created_at="2026-12-28T13:00:00+00:00",
                        target_date="2026-12-28",
                        horizon_type="DAILY_CLOSE",
                        horizon_days=1.0,
                        base_price=140.0,
                        predicted_price=bad_val,
                        low_68=138.0,
                        high_68=145.0,
                        low_95=135.0,
                        high_95=148.0,
                        factor_scores={k: 0.1 for k in FACTOR_KEYS},
                        weights_used=dict(DEFAULT_WEIGHTS),
                    )
                    self.assertEqual(pid, -1)

                    snap_rc = db.save_price_snapshot(
                        timestamp="2026-12-28T13:00:00+00:00",
                        session_type="REGULAR",
                        price=bad_val,
                    )
                    self.assertEqual(snap_rc, -1)

            with sqlite3.connect(tmp_db) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0], 0)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM price_snapshots").fetchone()[0], 0)

            # Valid prediction should refuse invalid actual_price during resolve_prediction
            valid_id = db.log_prediction(
                created_at="2026-12-28T13:00:00+00:00",
                target_date="2026-12-28",
                horizon_type="DAILY_CLOSE",
                horizon_days=1.0,
                base_price=140.0,
                predicted_price=142.0,
                low_68=138.0,
                high_68=145.0,
                low_95=135.0,
                high_95=148.0,
                factor_scores={k: 0.1 for k in FACTOR_KEYS},
                weights_used=dict(DEFAULT_WEIGHTS),
            )
            self.assertGreater(valid_id, 0)
            with self.assertLogs("data.database", level="WARNING"):
                for bad_actual in (float("nan"), float("inf"), 0.0, -5.0):
                    db.resolve_prediction(valid_id, actual_price=bad_actual)

            self.assertEqual(len(_get_unresolved_predictions(tmp_db)), 1)

    def test_cleanup_holiday_predictions(self):
        """Verifies cleanup_holiday_predictions deletes live holiday/weekend rows while preserving valid trading days."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "test.db")
            db = TrackerDatabase(db_path=tmp_db)

            # 4 non-trading dates (3 holidays + 1 weekend) and 2 valid trading dates
            test_rows = [
                ("2026-11-26", "DAILY_CLOSE", False),  # Thanksgiving
                ("2026-12-25", "DAILY_CLOSE", False),  # Christmas
                ("2027-01-01", "MARKET_OPEN", False),  # New Year's Day
                ("2026-12-26", "DAILY_CLOSE", False),  # Saturday
                ("2026-12-28", "DAILY_CLOSE", False),  # Valid Monday
                ("2026-12-29", "MARKET_OPEN", False),  # Valid Tuesday
                ("2026-12-25", "DAILY_CLOSE", True),   # Backtest row (should not be deleted by live cleanup)
            ]
            for dt_str, horizon, is_bt in test_rows:
                db.log_prediction(
                    created_at="2026-11-20T12:00:00+00:00",
                    target_date=dt_str,
                    horizon_type=horizon,
                    horizon_days=1.0,
                    base_price=140.0,
                    predicted_price=141.0,
                    low_68=138.0,
                    high_68=144.0,
                    low_95=135.0,
                    high_95=147.0,
                    factor_scores={k: 0.0 for k in FACTOR_KEYS},
                    weights_used=dict(DEFAULT_WEIGHTS),
                    is_backtest=is_bt,
                )

            deleted = db.cleanup_holiday_predictions()
            self.assertEqual(deleted, 4)

            with sqlite3.connect(tmp_db) as conn:
                remaining_live = [
                    r[0]
                    for r in conn.execute(
                        "SELECT target_date FROM predictions WHERE is_backtest = 0 ORDER BY target_date ASC"
                    ).fetchall()
                ]
                remaining_bt = conn.execute(
                    "SELECT COUNT(*) FROM predictions WHERE is_backtest = 1"
                ).fetchone()[0]

            self.assertEqual(remaining_live, ["2026-12-28", "2026-12-29"])
            self.assertEqual(remaining_bt, 1)

    def test_check_integrity_returns_true(self):
        """Verifies check_integrity() returns True on fresh temp DB and copied production DB."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            fresh_db = TrackerDatabase(db_path=os.path.join(tmp_dir, "fresh.db"))
            self.assertTrue(fresh_db.check_integrity())

            prod_copy = os.path.join(tmp_dir, "prod_copy.db")
            shutil.copy2(DB_PATH, prod_copy)
            copied_db = TrackerDatabase(db_path=prod_copy)
            self.assertTrue(copied_db.check_integrity())


class TestMarketFetcherHardening(unittest.TestCase):
    def test_classify_market_session_holiday_closed_and_regular(self):
        """Verifies classify_market_session returns HOLIDAY_CLOSED on US holidays and WEEKEND_OVERNIGHT on weekends."""
        self.assertEqual(
            MarketDataFetcher.classify_market_session(datetime(2026, 11, 26, 11, 0, tzinfo=ET_ZONE)),
            "HOLIDAY_CLOSED",
        )
        self.assertEqual(
            MarketDataFetcher.classify_market_session(datetime(2026, 12, 25, 14, 0, tzinfo=ET_ZONE)),
            "HOLIDAY_CLOSED",
        )
        self.assertEqual(
            MarketDataFetcher.classify_market_session(datetime(2027, 1, 1, 10, 0, tzinfo=ET_ZONE)),
            "HOLIDAY_CLOSED",
        )
        self.assertEqual(
            MarketDataFetcher.classify_market_session(datetime(2025, 1, 9, 12, 0, tzinfo=ET_ZONE)),
            "HOLIDAY_CLOSED",
        )
        self.assertEqual(
            MarketDataFetcher.classify_market_session(datetime(2026, 12, 26, 12, 0, tzinfo=ET_ZONE)),
            "WEEKEND_OVERNIGHT",
        )
        self.assertEqual(
            MarketDataFetcher.classify_market_session(datetime(2026, 12, 28, 11, 0, tzinfo=ET_ZONE)),
            "REGULAR",
        )
        self.assertEqual(
            MarketDataFetcher.classify_market_session(datetime(2026, 12, 28, 8, 0, tzinfo=ET_ZONE)),
            "PRE_MARKET",
        )

    @patch("data.market_fetcher.time.sleep", return_value=None)
    @patch("data.market_fetcher.yf.Ticker")
    def test_fast_live_tick_nan_handling_and_fallback_flagging(self, mock_ticker_cls, _mock_sleep):
        """Verifies NaN fast_info values trigger fallback flagging and finite positive prices (no network)."""
        # Case 1: fast_info returns NaN AND history fails -> static fallback with is_fallback_data=True
        bad_ticker = MagicMock()
        bad_ticker.fast_info = {
            "lastPrice": float("nan"),
            "regularMarketPreviousClose": float("nan"),
            "dayHigh": float("nan"),
            "dayLow": float("nan"),
            "open": float("nan"),
            "lastVolume": 0,
        }
        bad_ticker.history.side_effect = RuntimeError("Yahoo Finance unavailable")
        mock_ticker_cls.return_value = bad_ticker

        fetcher = MarketDataFetcher(symbol="NVDA")
        with self.assertLogs("data.market_fetcher", level="WARNING"):
            tick = fetcher.get_fast_live_tick()
        self.assertTrue(tick.get("is_fallback_data", False))
        self.assertTrue(math.isfinite(tick["price"]) and tick["price"] > 0)
        self.assertTrue(math.isfinite(tick["prev_regular_close"]) and tick["prev_regular_close"] > 0)

        # Case 2: fast_info fails, but real non-fallback daily_df is available -> uses last real close
        real_daily = _make_synthetic_daily_df(end_date=date(2026, 12, 28), n_days=30, is_fallback=False)
        expected_last_close = round(float(real_daily["Close"].iloc[-1]), 3)
        partial_ticker = MagicMock()
        partial_ticker.fast_info = {"lastPrice": float("nan")}
        partial_ticker.history.return_value = real_daily
        mock_ticker_cls.return_value = partial_ticker

        fetcher2 = MarketDataFetcher(symbol="NVDA")
        with self.assertLogs("data.market_fetcher", level="WARNING"):
            tick2 = fetcher2.get_fast_live_tick()
        self.assertAlmostEqual(tick2["price"], expected_last_close, places=2)
        self.assertTrue(math.isfinite(tick2["price"]) and tick2["price"] > 0)

        # Case 3: healthy live fast_info -> is_fallback_data=False and exact live price
        good_ticker = MagicMock()
        good_ticker.fast_info = {
            "lastPrice": 146.75,
            "regularMarketPreviousClose": 142.10,
            "dayHigh": 148.00,
            "dayLow": 143.50,
            "open": 144.00,
            "lastVolume": 95_000_000,
            "yearHigh": 212.00,
            "yearLow": 90.00,
        }
        good_ticker.history.return_value = real_daily
        mock_ticker_cls.return_value = good_ticker

        fetcher3 = MarketDataFetcher(symbol="NVDA")
        tick3 = fetcher3.get_fast_live_tick()
        self.assertFalse(tick3.get("is_fallback_data", True))
        self.assertAlmostEqual(tick3["price"], 146.75, places=3)

        # Case 4: lazy FastInfo raises on optional fields (yearHigh/yearLow/lastVolume) while lastPrice is valid
        class _PartialFastInfo:
            def __getitem__(self, key):
                if key == "lastPrice":
                    return 147.25
                raise KeyError(key)

            def get(self, key, default=None):
                if key in ("regularMarketPreviousClose", "dayHigh", "dayLow", "open"):
                    return 146.0
                raise RuntimeError(f"lazy field {key} unavailable")

        flaky_opt_ticker = MagicMock()
        flaky_opt_ticker.fast_info = _PartialFastInfo()
        flaky_opt_ticker.history.return_value = real_daily
        mock_ticker_cls.return_value = flaky_opt_ticker

        fetcher4 = MarketDataFetcher(symbol="NVDA")
        tick4 = fetcher4.get_fast_live_tick()
        self.assertFalse(tick4.get("is_fallback_data", True))
        self.assertAlmostEqual(tick4["price"], 147.25, places=3)

    @patch("data.market_fetcher.time.sleep", return_value=None)
    @patch("data.market_fetcher.yf.Ticker")
    def test_session_breakdown_flags_fallback_data(self, mock_ticker_cls, _mock_sleep):
        """Verifies get_session_breakdown propagates is_fallback_data=True when upstream feeds fail."""
        bad_ticker = MagicMock()
        bad_ticker.fast_info = {"lastPrice": float("nan")}
        bad_ticker.history.side_effect = RuntimeError("timeout")
        mock_ticker_cls.return_value = bad_ticker

        fetcher = MarketDataFetcher(symbol="NVDA")
        with self.assertLogs("data.market_fetcher", level="WARNING"):
            breakdown = fetcher.get_session_breakdown(force_refresh=True)
        self.assertTrue(breakdown.get("is_fallback_data", False))
        self.assertTrue(math.isfinite(breakdown["current_price"]) and breakdown["current_price"] > 0)


class TestFactorEngineHardening(unittest.TestCase):
    def test_ewma_30d_blended_daily_vol_responds_to_recent_spike(self):
        """Verifies daily_vol blends RiskMetrics EWMA (lambda=0.94) with 30d sample std and responds faster to spikes."""
        engine = MultiFactorEngine()

        calm_rets = [0.004 if i % 2 == 0 else -0.004 for i in range(60)]
        spike_rets = list(calm_rets)
        # Inject a 3-day ±6.5% volatility shock at the very end
        spike_rets[-3] = -0.065
        spike_rets[-2] = +0.065
        spike_rets[-1] = -0.065

        calm_df = _make_synthetic_daily_df(n_days=60, daily_returns=calm_rets)
        spike_df = _make_synthetic_daily_df(n_days=60, daily_returns=spike_rets)

        calm_tech = engine.compute_technical_structure(calm_df, float(calm_df["Close"].iloc[-1]))
        spike_tech = engine.compute_technical_structure(spike_df, float(spike_df["Close"].iloc[-1]))

        calm_vol = calm_tech["daily_volatility"]
        spike_vol = spike_tech["daily_volatility"]

        # Pure 30-day sample std on the spiked series (for comparison against EWMA-blended vol)
        closes_s = spike_df["Close"].astype(float)
        log_rets = np.log(closes_s / closes_s.shift(1)).dropna()
        pure_30d_std = float(log_rets.tail(30).std())

        self.assertTrue(math.isfinite(calm_vol) and calm_vol > 0)
        self.assertTrue(math.isfinite(spike_vol) and spike_vol > 0)
        self.assertGreater(spike_vol, calm_vol * 2.5)
        # Because the shock is in the last 3 bars, EWMA (lambda=0.94) exceeds the unweighted 30d std,
        # so the 50/50 blended daily_vol must strictly exceed pure 30d sample std.
        self.assertGreater(
            spike_vol,
            pure_30d_std,
            f"Expected EWMA-blended vol ({spike_vol:.5f}) > pure 30d std ({pure_30d_std:.5f})",
        )

    def test_compute_live_factors_finite_scores_on_nan_inputs(self):
        """Verifies all 5 factor scores and composite_score stay finite and clipped in [-1.0, 1.0] even with NaN inputs."""
        engine = MultiFactorEngine()
        df = _make_synthetic_daily_df(n_days=40)
        # Inject a NaN value inside the DataFrame to verify NaN resilience
        df.iloc[10, df.columns.get_loc("Close")] = float("nan")

        session_info = {
            "current_price": 142.0,
            "extended_change_pct": float("nan"),
            "active_session": "REGULAR",
        }
        multi_asset = {
            "NQ=F": {"change_1d_pct": float("nan")},
            "ES=F": {"change_1d_pct": float("inf")},
            "TSM": {"change_1d_pct": float("-inf")},
            "SMH": {"change_1d_pct": float("nan"), "change_5d_pct": float("nan")},
            "AMD": {"change_1d_pct": float("nan")},
            "AVGO": {"change_1d_pct": 1.5},
            "MSFT": {"change_1d_pct": -0.5},
            "^VIX": {"price": float("nan"), "change_1d_pct": float("nan")},
            "^TNX": {"price": 4.2, "change_1d_pct": float("nan")},
            "DX-Y.NYB": {"price": 104.0, "change_1d_pct": float("nan")},
        }
        whale_data = {
            "whale_composite_score": float("nan"),
            "block_volume": {
                "net_block_flow_B": 0.0,
                "relative_volume_20d": 1.0,
                "intraday_whale_sweeps_count": 0,
            },
            "institutional": {
                "weighted_position_change_pct": 0.0,
                "top_holders_total_value_B": 100.0,
            },
            "insider": {"insider_score": 0.0},
        }

        result = engine.compute_live_factors(
            daily_df=df,
            session_info=session_info,
            multi_asset=multi_asset,
            whale_data=whale_data,
            news_items=[],
            weights=dict(DEFAULT_WEIGHTS),
        )

        self.assertTrue(math.isfinite(result["composite_score"]))
        self.assertGreaterEqual(result["composite_score"], -1.0)
        self.assertLessEqual(result["composite_score"], 1.0)
        for k in FACTOR_KEYS:
            score = result["scores"][k]
            self.assertTrue(math.isfinite(score), f"Factor {k} score is not finite: {score}")
            self.assertGreaterEqual(score, -1.0)
            self.assertLessEqual(score, 1.0)
        self.assertTrue(math.isfinite(result["technicals"]["daily_volatility"]))
        self.assertGreater(result["technicals"]["daily_volatility"], 0.0)


class TestEngineServiceAndCliHardening(unittest.TestCase):
    def test_service_blocks_all_db_writes_on_fallback_data(self):
        """Verifies get_full_dashboard_payload writes zero rows to any table when is_fallback_data=True."""
        from simulator.engine_service import NVDAQuantService

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "fallback_guard.db")
            shutil.copy2(DB_PATH, tmp_db)
            svc = NVDAQuantService(db_path=tmp_db)

            def _table_counts() -> dict[str, int]:
                with sqlite3.connect(tmp_db) as conn:
                    return {
                        tbl: conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                        for tbl in (
                            "historical_daily_prices",
                            "price_snapshots",
                            "factor_snapshots",
                            "predictions",
                            "whale_events",
                        )
                    }

            before = _table_counts()

            fb_df = _make_synthetic_daily_df(end_date=date(2026, 12, 29), n_days=40, is_fallback=True)
            svc.fetcher.get_nvda_daily = lambda period="5y", force_refresh=False: fb_df
            svc.fetcher.get_nvda_intraday = lambda *a, **kw: pd.DataFrame()
            svc.fetcher.get_session_breakdown = lambda force_refresh=False: {
                "symbol": "NVDA",
                "current_price": 189.02,
                "last_regular_close": 181.60,
                "prev_regular_close": 181.60,
                "day_open": 191.14,
                "day_high": 194.895,
                "day_low": 187.72,
                "extended_change_pct": 0.0,
                "active_session": "HOLIDAY_CLOSED",
                "latest_daily_volume": 71_000_000,
                "vwap_intraday": 189.02,
                "is_fallback_data": True,
                "timestamp_et": "2026-12-29 12:00:00 ET",
            }
            svc.fetcher.get_multi_asset_context = lambda force_refresh=False: {}
            svc.fetcher.get_news_headlines = lambda force_refresh=False: []
            svc.fetcher.get_ohlcv_candles = lambda timeframe="1D", limit=255, force_refresh=False: []
            svc.whale_tracker.analyze_whale_activity = lambda **kw: {
                "whale_composite_score": 0.2,
                "institutional": {
                    "institutional_score": 0.0,
                    "weighted_position_change_pct": 0.0,
                    "top_holders_total_value_B": 0.0,
                    "holders": [],
                    "events": [],
                },
                "insider": {"insider_score": 0.0, "events": [], "transactions": []},
                "block_volume": {
                    "block_flow_score": 0.4,
                    "net_block_flow_B": 1.2,
                    "relative_volume_20d": 2.1,
                    "intraday_whale_sweeps_count": 1,
                    "events": [],
                },
                "events": [
                    {
                        "event_date": "2026-12-29",
                        "event_type": "BLOCK_ACCUMULATION",
                        "entity_name": "SYNTHETIC_FALLBACK_TEST",
                        "role_or_source": "Synthetic",
                        "action_direction": "BUY",
                        "shares": 1_000_000.0,
                        "estimated_value_usd": 189_020_000.0,
                        "impact_score": 0.5,
                        "summary": "Synthetic event that must never be persisted on fallback",
                    }
                ],
            }

            payload = svc.get_full_dashboard_payload()
            self.assertTrue(payload["market"]["is_fallback_data"])
            after = _table_counts()
            self.assertEqual(after, before, f"Fallback run mutated DB tables: before={before}, after={after}")

    def test_cli_write_json_atomic_replaces_cleanly(self):
        """Verifies cli.write_json_atomic writes valid JSON atomically with no leftover temp files."""
        import json
        from cli import write_json_atomic

        with tempfile.TemporaryDirectory() as tmp_dir:
            target = os.path.join(tmp_dir, "snapshot.json")
            write_json_atomic(target, {"status": "ok", "value": 42})
            with open(target, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data, {"status": "ok", "value": 42})
            self.assertEqual(os.listdir(tmp_dir), ["snapshot.json"])


if __name__ == "__main__":
    unittest.main()
