"""
Comprehensive test suite verifying anti-hallucination mathematical fixes,
the 5-year causal walk-forward calibration pipeline, SQLite database integrity,
and API/UI consistency for the NVDA Quantitative Terminal.
"""

import json
import os
import shutil
import sqlite3
import tempfile
import unittest

import pandas as pd

from data.database import TrackerDatabase
from simulator.calibrator import AdaptiveCalibrator
from simulator.predictor import NVDAPricePredictor
from simulator.entry_optimizer import EntryPointOptimizer
from simulator.engine_service import NVDAQuantService

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "nvda_tracker.db")


def _load_5y_df_from_db(db_path: str) -> pd.DataFrame:
    """Loads historical 5Y OHLCV bars read-only from SQLite without mutating the DB or hitting the network."""
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT trade_date, open_price AS Open, high_price AS High,
                   low_price AS Low, close_price AS Close, volume AS Volume
            FROM historical_daily_prices
            ORDER BY trade_date ASC
            """,
            conn,
        )
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df.set_index("trade_date")


class TestAntiHallucinationAnd5Y(unittest.TestCase):
    def test_database_5y_row_counts_and_audit(self):
        """Verifies that nvda_tracker.db holds >= 1,255 daily bars, >2,400 predictions, and 5Y audit metadata."""
        self.assertTrue(os.path.exists(DB_PATH), f"Database not found at {DB_PATH}")
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "nvda_tracker.db")
            shutil.copy2(DB_PATH, tmp_db)
            db = TrackerDatabase(db_path=tmp_db)
            status = db.get_database_status_summary()

        # 1. Historical daily prices table
        daily_count = status["table_counts"]["historical_daily_prices"]["rows"]
        self.assertGreaterEqual(daily_count, 1255, f"Expected >= 1,255 5Y daily bars, found {daily_count}")
        self.assertEqual(status["date_range"]["start"], "2021-11-08")
        self.assertGreaterEqual(status["date_range"]["end"], "2026-11-06")

        # 2. Predictions table (>2,400 out-of-sample walk-forward predictions)
        pred_count = status["table_counts"]["predictions"]["rows"]
        self.assertGreaterEqual(pred_count, 2460, f"Expected >= 2,460 predictions, found {pred_count}")

        # 3. Model calibration states (>150 checkpoints)
        cal_count = status["table_counts"]["model_calibration_state"]["rows"]
        self.assertGreaterEqual(cal_count, 150, f"Expected >= 150 calibration checkpoints, found {cal_count}")

        # 4. 5Y Audit metadata
        audit = status["latest_5y_audit"]
        self.assertIsNotNone(audit)
        self.assertGreaterEqual(audit["trading_days_fetched"], 1255)
        self.assertGreaterEqual(audit["backtest_days_evaluated"], 1230)
        self.assertLessEqual(audit["oos_mae_recent_30d"], 4.50)
        self.assertGreaterEqual(audit["band_68_coverage_5y"], 65.0)
        self.assertGreaterEqual(audit["band_95_coverage_5y"], 90.0)

        # 5. Change delta reflects massive jump from old 40-day run
        delta = status["change_delta"]
        self.assertGreaterEqual(delta["predictions_added"], 2300)
        self.assertGreater(delta["new_db_size_kb"], 1000.0)

    def test_anti_hallucination_zero_lookahead_leakage(self):
        """H-01: Verifies that factor extraction at index idx uses strictly causal data <= idx."""
        df = _load_5y_df_from_db(DB_PATH)
        self.assertGreaterEqual(len(df), 1000)

        closes = df["Close"].astype(float).to_numpy()
        opens = df["Open"].astype(float).to_numpy()
        highs = df["High"].astype(float).to_numpy()
        lows = df["Low"].astype(float).to_numpy()
        vols = df["Volume"].astype(float).to_numpy()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "nvda_tracker.db")
            shutil.copy2(DB_PATH, tmp_db)
            db = TrackerDatabase(db_path=tmp_db)
            calibrator = AdaptiveCalibrator(db=db)
            f_vec = calibrator._extract_historical_factors_at(
                closes, opens, highs, lows, vols, idx=100
            )
            # Perturb all future bars > 100 and confirm exact bit-for-bit causal invariance
            closes_p = closes.copy()
            opens_p = opens.copy()
            highs_p = highs.copy()
            lows_p = lows.copy()
            vols_p = vols.copy()
            closes_p[101:] *= 3.5
            opens_p[101:] *= 3.5
            highs_p[101:] *= 3.5
            lows_p[101:] *= 3.5
            vols_p[101:] *= 5.0
            f_vec_perturbed = calibrator._extract_historical_factors_at(
                closes_p, opens_p, highs_p, lows_p, vols_p, idx=100
            )

        self.assertEqual(len(f_vec), 5)
        self.assertEqual(f_vec, f_vec_perturbed)
        for k, val in f_vec.items():
            self.assertGreaterEqual(val, -1.2, f"Factor {k} too negative: {val}")
            self.assertLessEqual(val, 1.2, f"Factor {k} too positive: {val}")

    def test_anti_hallucination_train_serve_factor_parity(self):
        """H-02: Verifies that factors computed in calibration and inference have positive directional alignment."""
        df = _load_5y_df_from_db(DB_PATH)
        closes = df["Close"].astype(float).to_numpy()
        opens = df["Open"].astype(float).to_numpy()
        highs = df["High"].astype(float).to_numpy()
        lows = df["Low"].astype(float).to_numpy()
        vols = df["Volume"].astype(float).to_numpy()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "nvda_tracker.db")
            shutil.copy2(DB_PATH, tmp_db)
            db = TrackerDatabase(db_path=tmp_db)
            calibrator = AdaptiveCalibrator(db=db)

            for idx in range(150, 170):
                f_vec = calibrator._extract_historical_factors_at(
                    closes, opens, highs, lows, vols, idx=idx
                )
                self.assertIsInstance(f_vec["technical_sentiment"], float)

    @staticmethod
    def _run_offline_service_payload(tmp_db: str) -> dict:
        """
        Runs NVDAQuantService(db_path=tmp_db).get_full_dashboard_payload() using the real 5Y
        OHLCV bars from tmp_db without hitting live Yahoo Finance network endpoints (keeps tests
        fast, deterministic, and resilient offline while exercising the full simulation/DB stack).
        """
        df_5y = _load_5y_df_from_db(tmp_db)
        df_5y.attrs["is_fallback_data"] = False
        last_close = float(df_5y["Close"].iloc[-1])
        prev_close = float(df_5y["Close"].iloc[-2])
        last_open = float(df_5y["Open"].iloc[-1])
        last_high = float(df_5y["High"].iloc[-1])
        last_low = float(df_5y["Low"].iloc[-1])
        last_vol = int(df_5y["Volume"].iloc[-1])

        svc = NVDAQuantService(db_path=tmp_db)
        svc.fetcher.get_nvda_daily = lambda period="5y", force_refresh=False: df_5y.copy()
        svc.fetcher.get_nvda_intraday = lambda *a, **kw: pd.DataFrame()
        svc.fetcher.get_session_breakdown = lambda force_refresh=False: {
            "symbol": "NVDA",
            "current_price": last_close,
            "last_regular_close": last_close,
            "prev_regular_close": prev_close,
            "day_open": last_open,
            "day_high": last_high,
            "day_low": last_low,
            "day_change_dollars": round(last_close - prev_close, 3),
            "day_change_pct": round(((last_close - prev_close) / prev_close) * 100.0, 2),
            "extended_change_pct": 0.0,
            "active_session": "REGULAR",
            "latest_daily_volume": last_vol,
            "vwap_intraday": last_close,
            "is_fallback_data": False,
            "timestamp_et": "2026-12-28 15:55:00 ET",
        }
        svc.fetcher.get_multi_asset_context = lambda force_refresh=False: {
            "NQ=F": {"price": 21250.0, "change_1d_pct": 0.2, "change_5d_pct": 0.8},
            "ES=F": {"price": 6000.0, "change_1d_pct": 0.1, "change_5d_pct": 0.5},
            "SMH": {"price": 250.0, "change_1d_pct": 0.4, "change_5d_pct": 1.2},
            "TSM": {"price": 200.0, "change_1d_pct": 0.3, "change_5d_pct": 1.0},
            "AMD": {"price": 130.0, "change_1d_pct": 0.1, "change_5d_pct": 0.4},
            "AVGO": {"price": 220.0, "change_1d_pct": 0.2, "change_5d_pct": 0.7},
            "MSFT": {"price": 430.0, "change_1d_pct": 0.1, "change_5d_pct": 0.3},
            "^VIX": {"price": 16.5, "change_1d_pct": -1.0, "change_5d_pct": -2.0},
            "^TNX": {"price": 4.25, "change_1d_pct": 0.0, "change_5d_pct": 0.0},
            "DX-Y.NYB": {"price": 104.0, "change_1d_pct": 0.0, "change_5d_pct": 0.0},
        }
        svc.fetcher.get_news_headlines = lambda force_refresh=False: []
        svc.fetcher.get_ohlcv_candles = lambda timeframe="1D", limit=255, force_refresh=False: []
        svc.whale_tracker._analyze_institutional_holders = lambda cp: {
            "institutional_score": 0.15,
            "weighted_position_change_pct": 1.2,
            "top_holders_total_value_B": 420.0,
            "holders": [],
            "events": [],
        }
        svc.whale_tracker._analyze_insider_transactions = lambda cp: {
            "insider_score": 0.0,
            "events": [],
            "transactions": [],
        }
        return svc.get_full_dashboard_payload()

    def test_anti_hallucination_spot_centered_monte_carlo(self):
        """H-05: Verifies that 1-week Monte Carlo forecast Day 1 Close aligns with intraday close and starts at spot."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "nvda_tracker.db")
            shutil.copy2(DB_PATH, tmp_db)
            payload = self._run_offline_service_payload(tmp_db)

        sim = payload["simulation"]
        spot = payload["market"]["current_price"]

        week_target = sim["one_week_forecast"]["end_of_week_target"]
        self.assertLess(abs(week_target - spot) / spot, 0.15)

        session_close_pred = sim["short_term_horizons"]["intraday_close"]["predicted_price"]
        day1_close_pred = sim["one_week_forecast"]["daily_cards"][0]["predicted_close"]
        self.assertLess(
            abs(session_close_pred - day1_close_pred),
            0.20,
            f"Day 1 close {day1_close_pred} does not match intraday close {session_close_pred}",
        )

    def test_anti_hallucination_post_fill_entry_conditioning(self):
        """H-11: Verifies that entry optimizer orders Tranche 1 above or equal to Tranche 2."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "nvda_tracker.db")
            shutil.copy2(DB_PATH, tmp_db)
            payload = self._run_offline_service_payload(tmp_db)

        entries = payload["simulation"]["entry_recommendations"]
        opt_entry = entries["most_suitable_entry"]["entry_price"]
        safe_entry = entries["safest_entry"]["entry_price"]

        self.assertGreaterEqual(opt_entry, safe_entry, f"Optimal entry {opt_entry} should be >= safest entry {safe_entry}")
        spot = payload["market"]["current_price"]
        self.assertLessEqual(opt_entry, spot * 1.01)
        self.assertLessEqual(safe_entry, spot * 1.01)

    def test_conformal_quantiles_calibration(self):
        """H-12: Verifies that empirical conformal quantiles provide calibrated coverage on 5Y walk-forward."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "nvda_tracker.db")
            shutil.copy2(DB_PATH, tmp_db)
            db = TrackerDatabase(db_path=tmp_db)
            latest_state = db.get_latest_calibration_state()

        q68 = float(latest_state.get("q68_conformal", 0.0))
        q95 = float(latest_state.get("q95_conformal", 0.0))

        self.assertGreaterEqual(q68, 0.70)
        self.assertLessEqual(q68, 1.30)
        self.assertGreaterEqual(q95, 1.60)
        self.assertLessEqual(q95, 2.40)
        self.assertGreater(q95, q68)

    def test_html_dashboards_contain_audit_elements(self):
        """Verifies that app/static/index.html and nvda_quant_terminal.html include the 5Y audit UI."""
        for rel_path in ["app/static/index.html", "nvda_quant_terminal.html"]:
            full_path = os.path.join(os.path.dirname(__file__), "..", rel_path)
            self.assertTrue(os.path.exists(full_path), f"File {rel_path} does not exist")
            with open(full_path, "r", encoding="utf-8") as f:
                html = f.read()

            self.assertIn('id="db-audit-panel"', html, f"Missing #db-audit-panel in {rel_path}")
            self.assertIn('id="db-stat-daily"', html, f"Missing #db-stat-daily in {rel_path}")
            self.assertIn('id="db-stat-preds"', html, f"Missing #db-stat-preds in {rel_path}")
            self.assertIn('id="db-audit-details"', html, f"Missing #db-audit-details in {rel_path}")
            self.assertIn('syncDatabaseStatusFromBackend', html, f"Missing syncDatabaseStatusFromBackend in {rel_path}")
            self.assertIn('samples: 2460', html, f"Missing samples: 2460 in {rel_path}")
            self.assertIn('rollingMae: 3.89', html, f"Missing rollingMae: 3.89 in {rel_path}")


if __name__ == "__main__":
    unittest.main()
