"""
Multi-asset market data fetcher for NVDA, overnight/extended-hours sessions,
multi-timeframe OHLCV + MAVOL candlesticks (1m, 5m, 15m, 1D),
semiconductor supply chain peers, and macro regime indicators.
"""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, TypeVar
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

from data.market_calendar import is_us_market_holiday

logger = logging.getLogger(__name__)

ET_ZONE = ZoneInfo("America/New_York")

_T = TypeVar("_T")

RETRY_ATTEMPTS = 3
RETRY_BASE_DELAY_SECONDS = 0.75


def _retry_call(func: Callable[[], _T], what: str, attempts: int = RETRY_ATTEMPTS) -> _T:
    """Runs `func` up to `attempts` times with exponential backoff (0.75s * 2^attempt) between tries."""
    last_exc: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001 - network/library errors vary widely
            last_exc = exc
            if attempt < attempts - 1:
                delay = RETRY_BASE_DELAY_SECONDS * (2 ** attempt)
                logger.warning(
                    "%s failed (attempt %d/%d): %s; retrying in %.2fs", what, attempt + 1, attempts, exc, delay
                )
                time.sleep(delay)
            else:
                logger.warning("%s failed (attempt %d/%d): %s", what, attempt + 1, attempts, exc)
    assert last_exc is not None
    raise last_exc


def _is_valid_price(value: Any) -> bool:
    """True iff value converts to a finite float strictly greater than zero."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f) and f > 0.0


def _has_valid_closes(df: Optional[pd.DataFrame]) -> bool:
    """True iff df is non-empty and every Close is a finite positive number."""
    if df is None or df.empty or "Close" not in df.columns:
        return False
    closes = pd.to_numeric(df["Close"], errors="coerce").to_numpy(dtype=float)
    return bool(np.all(np.isfinite(closes)) and np.all(closes > 0.0))

PEER_TICKERS = {
    "NQ=F": "Nasdaq-100 Futures",
    "ES=F": "S&P 500 Futures",
    "SMH": "VanEck Semiconductor ETF",
    "TSM": "Taiwan Semiconductor (TSMC)",
    "AMD": "Advanced Micro Devices",
    "AVGO": "Broadcom Inc.",
    "MSFT": "Microsoft (Hyperscaler AI Capex)",
    "^VIX": "CBOE Volatility Index",
    "^TNX": "US 10-Year Treasury Yield",
    "DX-Y.NYB": "US Dollar Index (DXY)",
}


class MarketDataFetcher:
    """Fetches real-time NVDA quotes, multi-timeframe OHLCV + MAVOL candlesticks, and peer/macro context."""

    def __init__(self, symbol: str = "NVDA", cache_ttl_seconds: int = 15) -> None:
        self.symbol = symbol
        self.cache_ttl = cache_ttl_seconds
        self._cache: Dict[str, Any] = {}
        self._cache_ts: Dict[str, float] = {}

    def _is_fresh(self, key: str, ttl: Optional[float] = None) -> bool:
        max_age = ttl if ttl is not None else self.cache_ttl
        return key in self._cache and (time.time() - self._cache_ts.get(key, 0.0)) < max_age

    def _set_cache(self, key: str, val: Any) -> Any:
        self._cache[key] = val
        self._cache_ts[key] = time.time()
        return val

    def get_fast_live_tick(self) -> Dict[str, Any]:
        """
        Fetches the real-time NVDA market quote directly from Yahoo Finance `fast_info`
        (matching Moomoo / TradingView exchange feed without artificial noise).
        """
        now_ts = time.time()
        prev_tick = float(self._cache.get("last_real_price", 0.0))

        # Poll Yahoo Finance fast_info with 1.0s freshness so 1-second UI updates get real market ticks
        is_fallback_data = False
        if not self._is_fresh("fast_info_quote", ttl=1.0):
            try:
                def _read_fast_info() -> Dict[str, Any]:
                    fi = yf.Ticker(self.symbol).fast_info
                    last_price = float(fi["lastPrice"])
                    if not _is_valid_price(last_price):
                        raise ValueError(f"invalid lastPrice {last_price!r}")

                    def _pick(*keys: str, default: Optional[float] = None) -> float:
                        for k in keys:
                            try:
                                v = fi.get(k)
                            except Exception:
                                v = None
                            if v is not None and _is_valid_price(v):
                                return float(v)
                        return last_price if default is None else default

                    prev_reg_close = _pick("regularMarketPreviousClose", "previousClose")
                    day_high = _pick("dayHigh")
                    day_low = _pick("dayLow")
                    day_open = _pick("open")
                    try:
                        raw_vol = fi.get("lastVolume")
                        last_vol = (
                            int(float(raw_vol))
                            if raw_vol is not None and math.isfinite(float(raw_vol))
                            else 0
                        )
                    except Exception:
                        last_vol = 0
                    year_high = _pick("yearHigh", default=day_high)
                    year_low = _pick("yearLow", default=day_low)
                    return {
                        "price": round(last_price, 3),
                        "prev_regular_close": round(prev_reg_close, 3),
                        "day_high": round(day_high, 3),
                        "day_low": round(day_low, 3),
                        "day_open": round(day_open, 3),
                        "volume": max(last_vol, 0),
                        "year_high": round(year_high, 3),
                        "year_low": round(year_low, 3),
                    }

                quote = _retry_call(_read_fast_info, f"{self.symbol} fast_info")
                self._set_cache("fast_info_quote", quote)
            except Exception as exc:
                logger.warning("%s fast_info unavailable, using fallback quote: %s", self.symbol, exc)
                quote = self._cache.get("fast_info_quote")
                if quote is None:
                    quote = self._quote_from_last_real_close()
                if quote is None:
                    is_fallback_data = True
                    quote = {
                        "price": 189.02,
                        "prev_regular_close": 181.60,
                        "day_high": 194.895,
                        "day_low": 187.72,
                        "day_open": 191.14,
                        "volume": 71000000,
                        "year_high": 243.37,
                        "year_low": 163.895,
                    }
        else:
            quote = self._cache["fast_info_quote"]

        live_price = round(float(quote["price"]), 3)
        prev_close = float(quote["prev_regular_close"])
        if prev_tick <= 0:
            prev_tick = live_price

        day_high = max(float(quote["day_high"]), live_price)
        day_low = min(float(quote["day_low"]), live_price)
        live_vol = int(quote["volume"])
        self._cache["last_real_price"] = live_price

        chg_dollars = round(live_price - prev_close, 3)
        chg_pct = round(((live_price - prev_close) / max(prev_close, 1.0)) * 100.0, 2)
        tick_dir = 1 if live_price > prev_tick else (-1 if live_price < prev_tick else (1 if chg_dollars >= 0 else -1))

        now_et = datetime.now(ET_ZONE)
        active_sess = self.classify_market_session(now_et)

        # Pull cached MAVOL metrics
        mavol = self._get_daily_mavol_metrics(current_vol=live_vol)

        return {
            "symbol": self.symbol,
            "price": live_price,
            "anchor_price": live_price,
            "prev_tick_price": round(prev_tick, 3),
            "tick_direction": tick_dir,
            "last_regular_close": prev_close,
            "prev_regular_close": prev_close,
            "change_dollars": chg_dollars,
            "extended_change_pct": chg_pct,
            "day_high": round(day_high, 3),
            "day_low": round(day_low, 3),
            "day_open": quote["day_open"],
            "volume": live_vol,
            "volume_m": round(live_vol / 1e6, 2),
            "mavol5_m": mavol["mavol5_m"],
            "mavol10_m": mavol["mavol10_m"],
            "mavol20_m": mavol["mavol20_m"],
            "year_high": quote["year_high"],
            "year_low": quote["year_low"],
            "active_session": active_sess,
            "timestamp_et": now_et.strftime("%Y-%m-%d %H:%M:%S ET"),
            "is_fallback_data": bool(is_fallback_data),
        }

    def _quote_from_last_real_close(self) -> Optional[Dict[str, Any]]:
        """Builds a quote from the latest real (non-fallback) daily bar, or None if unavailable."""
        try:
            daily_df = self.get_nvda_daily(period="5y", force_refresh=False)
            if daily_df is None or daily_df.empty or bool(daily_df.attrs.get("is_fallback_data", False)):
                return None
            last = daily_df.iloc[-1]
            close = float(last["Close"])
            if not _is_valid_price(close):
                return None
            prev_close = float(daily_df["Close"].iloc[-2]) if len(daily_df) >= 2 else close
            if not _is_valid_price(prev_close):
                prev_close = close

            def _val(col: str) -> float:
                v = last.get(col)
                return float(v) if v is not None and _is_valid_price(v) else close

            vol = last.get("Volume")
            vol_i = int(vol) if vol is not None and math.isfinite(float(vol)) and float(vol) > 0 else 0
            closes = daily_df["Close"].astype(float).tail(252)
            return {
                "price": round(close, 3),
                "prev_regular_close": round(prev_close, 3),
                "day_high": round(_val("High"), 3),
                "day_low": round(_val("Low"), 3),
                "day_open": round(_val("Open"), 3),
                "volume": vol_i,
                "year_high": round(float(closes.max()), 3),
                "year_low": round(float(closes.min()), 3),
            }
        except Exception as exc:
            logger.warning("Could not derive quote from last daily close: %s", exc)
            return None

    def _get_daily_mavol_metrics(self, current_vol: Optional[int] = None) -> Dict[str, float]:
        daily_df = self.get_nvda_daily(period="5y", force_refresh=False)
        if daily_df.empty:
            return {"vol_m": 71.0, "mavol5_m": 146.85, "mavol10_m": 124.89, "mavol20_m": 112.08}
        vols = daily_df["Volume"].astype(float).copy()
        if current_vol and current_vol > 0 and len(vols) > 0:
            vols.iloc[-1] = float(current_vol)
        v_m = vols / 1e6
        return {
            "vol_m": round(float(v_m.iloc[-1]), 3),
            "mavol5_m": round(float(v_m.tail(5).mean()), 3),
            "mavol10_m": round(float(v_m.tail(10).mean()), 3),
            "mavol20_m": round(float(v_m.tail(20).mean()), 3),
        }

    def get_nvda_daily(self, period: str = "5y", force_refresh: bool = False) -> pd.DataFrame:
        key = f"daily_{period}"
        if not force_refresh and self._is_fresh(key, ttl=30.0):
            return self._cache[key]

        try:
            df = _retry_call(
                lambda: yf.Ticker(self.symbol).history(period=period, interval="1d", auto_adjust=False),
                f"{self.symbol} daily history({period})",
            )
            if df is not None and not df.empty:
                df = df.dropna(subset=["Close"]).copy()
                if not _has_valid_closes(df):
                    logger.warning("%s daily history contained non-finite or non-positive closes; rejecting", self.symbol)
                else:
                    if df.index.tz is not None:
                        df.index = df.index.tz_convert(ET_ZONE)
                    else:
                        df.index = df.index.tz_localize("UTC").tz_convert(ET_ZONE)
                    df.attrs["is_fallback_data"] = False
                    return self._set_cache(key, df)
            else:
                logger.warning("%s daily history returned no data", self.symbol)
        except Exception as exc:
            logger.warning("%s daily history fetch failed: %s", self.symbol, exc)

        fallback_df = self._generate_fallback_daily()
        fallback_df.attrs["is_fallback_data"] = True
        return fallback_df

    def get_nvda_intraday(self, period: str = "5d", interval: str = "15m", prepost: bool = False, force_refresh: bool = False) -> pd.DataFrame:
        key = f"intra_{period}_{interval}_{prepost}"
        if not force_refresh and self._is_fresh(key, ttl=15.0):
            return self._cache[key]

        try:
            df = _retry_call(
                lambda: yf.Ticker(self.symbol).history(
                    period=period, interval=interval, prepost=prepost, auto_adjust=False
                ),
                f"{self.symbol} intraday history({period},{interval})",
            )
            if df is not None and not df.empty:
                df = df.dropna(subset=["Close"]).copy()
                if not _has_valid_closes(df):
                    logger.warning("%s intraday history contained non-finite or non-positive closes; rejecting", self.symbol)
                else:
                    if df.index.tz is not None:
                        df.index = df.index.tz_convert(ET_ZONE)
                    else:
                        df.index = df.index.tz_localize("UTC").tz_convert(ET_ZONE)
                    df.attrs["is_fallback_data"] = False
                    return self._set_cache(key, df)
            else:
                logger.warning("%s intraday history returned no data", self.symbol)
        except Exception as exc:
            logger.warning("%s intraday history fetch failed: %s", self.symbol, exc)

        return pd.DataFrame()

    def get_ohlcv_candles(
        self,
        timeframe: str = "1D",
        limit: int = 240,
        force_refresh: bool = False,
        session: str = "RTH",
    ) -> Dict[str, Any]:
        """
        Returns Moomoo / TradingView compatible OHLCV candlestick + MAVOL (5, 10, 20)
        and Moving Average (MA5, MA20, MA50, VWAP) series for:
          - '1m'  (1-day 1-minute bars)
          - '5m'  (5-day 5-minute bars)
          - '15m' (15-minute bars)
          - '1D'  (daily bars)
          - '5Y'  (5-year daily bars, up to 1,255+ bars)
        """
        raw_tf = timeframe.strip()
        if raw_tf.upper() in ("1D", "5Y"):
            tf = raw_tf.upper()
        else:
            tf = raw_tf.lower()

        if tf == "5Y" and limit <= 240:
            limit = 1300
        limit = max(15, min(int(limit), 2000))

        use_rth = session.upper() == "RTH"
        cache_key = f"ohlcv_candles_{tf}_{limit}_{session.upper()}"
        if not force_refresh and self._is_fresh(cache_key, ttl=8.0):
            return self._cache[cache_key]

        if tf == "1m":
            df = self.get_nvda_intraday(period="1d", interval="1m", prepost=not use_rth, force_refresh=force_refresh)
        elif tf == "5m":
            df = self.get_nvda_intraday(period="5d", interval="5m", prepost=not use_rth, force_refresh=force_refresh)
        elif tf == "15m":
            df = self.get_nvda_intraday(period="5d", interval="15m", prepost=not use_rth, force_refresh=force_refresh)
        else:
            if tf not in ("1D", "5Y"):
                tf = "1D"
            df = self.get_nvda_daily(period="5y", force_refresh=force_refresh)

        if df is None or df.empty:
            df = self.get_nvda_daily(period="5y", force_refresh=False)

        df = df.copy()
        # Filter out 0-volume placeholder 1m bars if followed by active bars, but keep the latest bar
        if tf in ("1m", "5m") and len(df) > 20:
            non_zero = df[df["Volume"] > 0]
            if len(non_zero) >= 20:
                df = non_zero

        # Sync the very last bar with live fast_info quote so chart matches header to the penny
        tick = self.get_fast_live_tick()
        if len(df) > 0 and not bool(df.attrs.get("is_fallback_data", False)):
            df.iloc[-1, df.columns.get_loc("Close")] = tick["price"]
            if tf in ("1D", "5Y"):
                df.iloc[-1, df.columns.get_loc("High")] = max(float(df["High"].iloc[-1]), float(tick["day_high"]))
                df.iloc[-1, df.columns.get_loc("Low")] = min(float(df["Low"].iloc[-1]), float(tick["day_low"]))
                if tick["volume"] > 0:
                    df.iloc[-1, df.columns.get_loc("Volume")] = tick["volume"]

        closes = df["Close"].astype(float)
        highs = df["High"].astype(float)
        lows = df["Low"].astype(float)
        vols = df["Volume"].astype(float)

        ma5 = closes.rolling(5, min_periods=1).mean()
        ma20 = closes.rolling(20, min_periods=1).mean()
        ma50 = closes.rolling(50, min_periods=1).mean()

        mavol5 = vols.rolling(5, min_periods=1).mean()
        mavol10 = vols.rolling(10, min_periods=1).mean()
        mavol20 = vols.rolling(20, min_periods=1).mean()

        # Rolling / session VWAP
        typ_p = (highs + lows + closes) / 3.0
        pv_cum = (typ_p * vols).rolling(20, min_periods=1).sum()
        v_cum = vols.rolling(20, min_periods=1).sum().replace(0, np.nan)
        vwap_s = (pv_cum / v_cum).fillna(closes)

        tail_df = df.tail(limit)
        candles: List[Dict[str, Any]] = []
        is_daily_tf = tf in ("1D", "5Y")
        for idx_ts, row in tail_df.iterrows():
            loc = df.index.get_loc(idx_ts)
            if isinstance(loc, slice):
                loc = loc.stop - 1
            elif isinstance(loc, np.ndarray):
                loc = int(np.where(loc)[0][-1])

            label = idx_ts.strftime("%Y-%m-%d") if is_daily_tf else idx_ts.strftime("%m/%d %H:%M")
            sess = "REGULAR" if is_daily_tf else self.classify_market_session(idx_ts)
            candles.append(
                {
                    "timestamp": idx_ts.isoformat(),
                    "label": label,
                    "open": round(float(row["Open"]), 3),
                    "high": round(float(row["High"]), 3),
                    "low": round(float(row["Low"]), 3),
                    "close": round(float(row["Close"]), 3),
                    "volume": int(row["Volume"]),
                    "ma5": round(float(ma5.iloc[loc]), 3),
                    "ma20": round(float(ma20.iloc[loc]), 3),
                    "ma50": round(float(ma50.iloc[loc]), 3),
                    "vwap": round(float(vwap_s.iloc[loc]), 3),
                    "mavol5": int(mavol5.iloc[loc]),
                    "mavol10": int(mavol10.iloc[loc]),
                    "mavol20": int(mavol20.iloc[loc]),
                    "session": sess,
                }
            )

        payload = {
            "symbol": self.symbol,
            "timeframe": tf,
            "count": len(candles),
            "quote": tick,
            "candles": candles,
        }
        return self._set_cache(cache_key, payload)

    @staticmethod
    def classify_market_session(dt_et: datetime) -> str:
        """Classifies an Eastern Time timestamp into REGULAR, PRE_MARKET, POST_MARKET, OVERNIGHT, WEEKEND_OVERNIGHT, or HOLIDAY_CLOSED."""
        if dt_et.weekday() >= 5:
            return "WEEKEND_OVERNIGHT"
        if is_us_market_holiday(dt_et):
            return "HOLIDAY_CLOSED"
        minutes = dt_et.hour * 60 + dt_et.minute
        if 9 * 60 + 30 <= minutes < 16 * 60:
            return "REGULAR"
        elif 4 * 60 <= minutes < 9 * 60 + 30:
            return "PRE_MARKET"
        elif 16 * 60 <= minutes < 20 * 60:
            return "POST_MARKET"
        return "OVERNIGHT"

    def get_session_breakdown(self, force_refresh: bool = False) -> Dict[str, Any]:
        """
        Extracts accurate real-time NVDA price, previous regular close,
        latest completed regular close, day high/low/open, real volume, MAVOL(5/10/20),
        and intraday VWAP without conflating regular-session returns with extended-hours gaps.
        """
        daily_df = self.get_nvda_daily(period="5y", force_refresh=force_refresh)
        intra_df = self.get_nvda_intraday(period="5d", interval="15m", force_refresh=force_refresh)
        tick = self.get_fast_live_tick()

        current_price = float(tick["price"])
        day_high = float(tick["day_high"])
        day_low = float(tick["day_low"])
        day_open = float(tick["day_open"])
        latest_daily_vol = int(tick["volume"])
        active_session = str(tick["active_session"])

        # Distinguish yesterday's regular close (iloc[-2]) from the latest completed regular close (iloc[-1])
        if not daily_df.empty and len(daily_df) >= 2:
            prev_day_close = round(float(daily_df["Close"].iloc[-2]), 3)
            last_reg_close = round(float(daily_df["Close"].iloc[-1]), 3)
        elif not daily_df.empty and len(daily_df) == 1:
            prev_day_close = round(float(daily_df["Close"].iloc[-1]), 3)
            last_reg_close = prev_day_close
        else:
            prev_day_close = float(tick["prev_regular_close"])
            last_reg_close = prev_day_close

        if active_session == "REGULAR":
            # During regular hours, the last completed regular close is yesterday's close
            ref_prev_close = prev_day_close
            ref_last_reg_close = prev_day_close
            change_dollars = round(current_price - ref_prev_close, 3)
            regular_change_pct = round(((current_price - ref_prev_close) / max(ref_prev_close, 1e-6)) * 100.0, 2)
            extended_change_pct = 0.0
        else:
            # During POST_MARKET, OVERNIGHT, WEEKEND_OVERNIGHT, or PRE_MARKET:
            # last_reg_close is the most recently completed 16:00 ET regular session close (daily_df["Close"].iloc[-1]),
            # and prev_day_close is the session before that (daily_df["Close"].iloc[-2]).
            ref_prev_close = prev_day_close
            ref_last_reg_close = last_reg_close
            change_dollars = round(current_price - ref_prev_close, 3)
            regular_change_pct = round(((ref_last_reg_close - ref_prev_close) / max(ref_prev_close, 1e-6)) * 100.0, 2)
            if abs(current_price - ref_last_reg_close) < 1e-4:
                extended_change_pct = 0.0
            else:
                extended_change_pct = round(
                    ((current_price - ref_last_reg_close) / max(ref_last_reg_close, 1e-6)) * 100.0, 2
                )

        # Compute intraday VWAP from today's 15m/1m bars
        vwap_intraday = round((day_high + day_low + current_price) / 3.0, 3)
        premarket_price: Optional[float] = None
        premarket_change_pct = 0.0
        premarket_volume = 0
        postmarket_price: Optional[float] = None
        postmarket_change_pct = 0.0
        postmarket_volume = 0

        if not intra_df.empty:
            intra_df = intra_df.copy()
            intra_df["session"] = [self.classify_market_session(ts) for ts in intra_df.index]
            latest_date = intra_df.index[-1].date()
            today_bars = intra_df[intra_df.index.date == latest_date]
            if not today_bars.empty and today_bars["Volume"].sum() > 0:
                typ_p = (today_bars["High"] + today_bars["Low"] + today_bars["Close"]) / 3.0
                vwap_intraday = round(float((typ_p * today_bars["Volume"]).sum() / today_bars["Volume"].sum()), 3)

            pre_bars = today_bars[today_bars["session"] == "PRE_MARKET"]
            if not pre_bars.empty:
                premarket_price = round(float(pre_bars.iloc[-1]["Close"]), 3)
                premarket_change_pct = round(
                    ((premarket_price - ref_prev_close) / max(ref_prev_close, 1e-6)) * 100.0, 2
                )
                premarket_volume = int(pre_bars["Volume"].sum())

            post_bars = today_bars[today_bars["session"] == "POST_MARKET"]
            if not post_bars.empty:
                postmarket_price = round(float(post_bars.iloc[-1]["Close"]), 3)
                postmarket_change_pct = round(
                    ((postmarket_price - ref_last_reg_close) / max(ref_last_reg_close, 1e-6)) * 100.0, 2
                )
                postmarket_volume = int(post_bars["Volume"].sum())

        avg_vol_20d = int(tick["mavol20_m"] * 1e6)

        return {
            "symbol": self.symbol,
            "current_price": current_price,
            "last_regular_close": ref_last_reg_close,
            "prev_regular_close": ref_prev_close,
            "change_dollars": change_dollars,
            "regular_change_pct": regular_change_pct,
            "extended_price": current_price,
            "extended_change_pct": extended_change_pct,
            "active_session": active_session,
            "premarket_price": premarket_price,
            "premarket_change_pct": premarket_change_pct,
            "premarket_volume": premarket_volume,
            "postmarket_price": postmarket_price,
            "postmarket_change_pct": postmarket_change_pct,
            "postmarket_volume": postmarket_volume,
            "vwap_intraday": vwap_intraday,
            "day_open": day_open,
            "day_high": day_high,
            "day_low": day_low,
            "year_high": tick["year_high"],
            "year_low": tick["year_low"],
            "avg_daily_volume_20d": avg_vol_20d,
            "latest_daily_volume": latest_daily_vol,
            "volume_m": tick["volume_m"],
            "mavol5_m": tick["mavol5_m"],
            "mavol10_m": tick["mavol10_m"],
            "mavol20_m": tick["mavol20_m"],
            "timestamp_et": tick["timestamp_et"],
            "is_fallback_data": bool(daily_df.attrs.get("is_fallback_data", False))
            or bool(tick.get("is_fallback_data", False)),
        }

    def get_multi_asset_context(self, force_refresh: bool = False) -> Dict[str, Dict[str, Any]]:
        """Fetches recent 5-day return and 1-day change for futures, semiconductor peers, and macro."""
        key = "multi_asset_context"
        if not force_refresh and self._is_fresh(key, ttl=45.0):
            return self._cache[key]

        results: Dict[str, Dict[str, Any]] = {}
        symbols = list(PEER_TICKERS.keys())
        try:
            raw = _retry_call(
                lambda: yf.download(
                    symbols,
                    period="10d",
                    interval="1d",
                    group_by="ticker",
                    progress=False,
                    threads=True,
                    auto_adjust=False,
                ),
                "peer context download(10d)",
            )
            for sym, label in PEER_TICKERS.items():
                try:
                    sub = raw[sym].dropna(subset=["Close"])
                    if len(sub) >= 2:
                        last_c = float(sub["Close"].iloc[-1])
                        prev_c = float(sub["Close"].iloc[-2])
                        c_5d = float(sub["Close"].iloc[-6]) if len(sub) >= 6 else float(sub["Close"].iloc[0])
                        chg_1d = ((last_c - prev_c) / prev_c) * 100.0 if prev_c != 0 else 0.0
                        chg_5d = ((last_c - c_5d) / c_5d) * 100.0 if c_5d != 0 else 0.0
                        results[sym] = {
                            "symbol": sym,
                            "name": label,
                            "price": round(last_c, 2),
                            "change_1d_pct": round(chg_1d, 2),
                            "change_5d_pct": round(chg_5d, 2),
                            "is_fallback_data": False,
                        }
                except Exception as exc:
                    logger.warning("Peer context for %s unavailable: %s", sym, exc)
                    continue
        except Exception as exc:
            logger.warning("Multi-asset context download failed: %s", exc)

        defaults = {
            "NQ=F": (21250.0, 0.0, 0.0),
            "ES=F": (6010.0, 0.0, 0.0),
            "SMH": (262.4, 0.0, 0.0),
            "TSM": (198.5, 0.0, 0.0),
            "AMD": (148.2, 0.0, 0.0),
            "AVGO": (182.0, 0.0, 0.0),
            "MSFT": (428.0, 0.0, 0.0),
            "^VIX": (16.5, 0.0, 0.0),
            "^TNX": (4.25, 0.0, 0.0),
            "DX-Y.NYB": (104.0, 0.0, 0.0),
        }
        for sym, label in PEER_TICKERS.items():
            if sym not in results:
                p, c1, c5 = defaults.get(sym, (100.0, 0.0, 0.0))
                results[sym] = {
                    "symbol": sym,
                    "name": label,
                    "price": p,
                    "change_1d_pct": c1,
                    "change_5d_pct": c5,
                    "is_fallback_data": True,
                }

        return self._set_cache(key, results)

    def get_historical_peer_panel(
        self,
        nvda_index: pd.Index,
        period: str = "5y",
        force_refresh: bool = False,
    ) -> Dict[str, np.ndarray]:
        """
        Downloads and caches 5-year daily Close series for all PEER_TICKERS,
        causally aligned to `nvda_index` by trade date (forward-fill only, strictly zero look-ahead).
        """
        key = f"peer_panel_{period}_{len(nvda_index)}"
        if not force_refresh and self._is_fresh(key, ttl=300.0):
            return self._cache[key]

        nvda_dates = pd.Index([pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in nvda_index])
        panel: Dict[str, np.ndarray] = {}
        symbols = list(PEER_TICKERS.keys())
        try:
            raw = _retry_call(
                lambda: yf.download(
                    symbols,
                    period=period,
                    interval="1d",
                    group_by="ticker",
                    progress=False,
                    threads=True,
                    auto_adjust=False,
                ),
                f"peer panel download({period})",
            )
            for sym in symbols:
                try:
                    sub = raw[sym].dropna(subset=["Close"]).copy()
                    if not sub.empty:
                        sub_dates = pd.Index([pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in sub.index])
                        s = pd.Series(sub["Close"].astype(float).values, index=sub_dates)
                        s = s[~s.index.duplicated(keep="last")]
                        # Reindex on union sorted dates, forward-fill only (causal), then select nvda_dates
                        union_idx = s.index.union(nvda_dates).sort_values()
                        aligned = s.reindex(union_idx).ffill().reindex(nvda_dates)
                        panel[sym] = aligned.values.astype(float)
                except Exception as exc:
                    logger.warning("Historical peer panel for %s unavailable: %s", sym, exc)
                    continue
        except Exception as exc:
            logger.warning("Historical peer panel download failed: %s", exc)

        return self._set_cache(key, panel)

    def get_news_headlines(self, force_refresh: bool = False) -> List[Dict[str, str]]:
        """Fetches recent news items for NVDA."""
        key = "nvda_news"
        if not force_refresh and self._is_fresh(key, ttl=120.0):
            return self._cache[key]

        headlines: List[Dict[str, str]] = []
        try:
            ticker = yf.Ticker(self.symbol)
            raw_news = ticker.news or []
            for item in raw_news[:10]:
                content = item.get("content", item)
                title = content.get("title") or item.get("title") or ""
                summary = content.get("summary") or content.get("description") or ""
                pub_date = content.get("pubDate") or ""
                provider = ""
                if isinstance(content.get("provider"), dict):
                    provider = content["provider"].get("displayName", "Market News")
                if title:
                    headlines.append(
                        {
                            "title": str(title),
                            "summary": str(summary)[:260],
                            "pub_date": str(pub_date),
                            "provider": str(provider or "Financial Wire"),
                        }
                    )
        except Exception as exc:
            logger.warning("%s news fetch failed: %s", self.symbol, exc)

        return self._set_cache(key, headlines)

    @staticmethod
    def _generate_fallback_daily(periods: int = 1255) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        dates = pd.date_range(end=datetime.now(ET_ZONE), periods=periods, freq="B")
        rets = rng.normal(0.0, 0.026, size=len(dates))
        closes = 165.0 * np.cumprod(1.0 + rets)
        opens = closes * (1.0 + rng.normal(0.0, 0.008, size=len(dates)))
        highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.012, 0.006, size=len(dates))))
        lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.012, 0.006, size=len(dates))))
        vols = rng.integers(35_000_000, 95_000_000, size=len(dates))
        df = pd.DataFrame(
            {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols},
            index=dates,
        )
        df.attrs["is_fallback_data"] = True
        return df
