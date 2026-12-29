"""
Multi-Factor Scoring Engine & Technical Support/Resistance Analyzer for NVDA.

Evaluates 5 normalized influencing factor domains in [-1.0, +1.0]:
1. whale_institutional  : High-volume institutional block flow, 13F accumulation, and SEC Form 4 insider activity
2. overnight_premarket  : Extended-hours NVDA action, Nasdaq-100 (NQ=F) / S&P (ES=F) futures, and TSMC overnight lead
3. sector_peers         : Semiconductor ETF (SMH), AMD, Broadcom (AVGO), and Hyperscaler AI capex proxy (MSFT)
4. macro_regime         : VIX volatility regime, 10Y Treasury yield (TNX), and US Dollar Index (DXY)
5. technical_sentiment  : RSI(14), MACD momentum, VWAP structure, Bollinger position, and News headline sentiment
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

BULLISH_TERMS = {
    "beat", "surge", "surges", "rally", "rallies", "upgrade", "buy", "outperform",
    "bullish", "record", "growth", "ai", "blackwell", "demand", "hyperscaler",
    "datacenter", "strong", "soar", "soars", "gain", "gains", "breakout", "partner",
    "expansion", "accelerate", "optimism", "profit", "leader", "upside",
}

BEARISH_TERMS = {
    "miss", "drop", "drops", "fall", "falls", "downgrade", "sell", "bearish",
    "cut", "tariff", "restriction", "ban", "probe", "antitrust", "delay", "weak",
    "slump", "plunge", "crash", "risk", "bubble", "warning", "overvalued", "pullback",
    "decline", "declines", "downside", "concern", "investigation",
}


class MultiFactorEngine:
    """Computes live and historical influencing factor vectors and technical price zones."""

    def compute_live_factors(
        self,
        daily_df: pd.DataFrame,
        session_info: Dict[str, Any],
        multi_asset: Dict[str, Dict[str, Any]],
        whale_data: Dict[str, Any],
        news_items: List[Dict[str, str]],
        weights: Dict[str, float],
    ) -> Dict[str, Any]:
        # 1. Whale & Institutional Factor
        whale_score = float(whale_data.get("whale_composite_score", 0.0))

        # 2. Overnight & Pre-Market Factor
        ext_chg = float(session_info.get("extended_change_pct", 0.0))
        nq_chg = float(multi_asset.get("NQ=F", {}).get("change_1d_pct", 0.0))
        es_chg = float(multi_asset.get("ES=F", {}).get("change_1d_pct", 0.0))
        tsm_chg = float(multi_asset.get("TSM", {}).get("change_1d_pct", 0.0))

        ext_norm = float(np.tanh(ext_chg / 2.2))
        nq_norm = float(np.tanh(nq_chg / 1.4))
        es_norm = float(np.tanh(es_chg / 1.2))
        tsm_norm = float(np.tanh(tsm_chg / 2.5))
        overnight_score = float(
            np.clip(0.42 * ext_norm + 0.30 * nq_norm + 0.10 * es_norm + 0.18 * tsm_norm, -1.0, 1.0)
        )

        # 3. Sector & Supply-Chain Peers Factor
        smh_1d = float(multi_asset.get("SMH", {}).get("change_1d_pct", 0.0))
        smh_5d = float(multi_asset.get("SMH", {}).get("change_5d_pct", 0.0))
        amd_1d = float(multi_asset.get("AMD", {}).get("change_1d_pct", 0.0))
        avgo_1d = float(multi_asset.get("AVGO", {}).get("change_1d_pct", 0.0))
        msft_1d = float(multi_asset.get("MSFT", {}).get("change_1d_pct", 0.0))

        sector_raw = (
            0.40 * np.tanh(smh_1d / 2.0)
            + 0.20 * np.tanh(smh_5d / 4.5)
            + 0.15 * np.tanh(amd_1d / 3.0)
            + 0.15 * np.tanh(avgo_1d / 2.5)
            + 0.10 * np.tanh(msft_1d / 1.8)
        )
        sector_score = float(np.clip(sector_raw, -1.0, 1.0))

        # 4. Macro & Volatility Regime Factor (inverted for VIX, Yields, Dollar)
        vix_level = float(multi_asset.get("^VIX", {}).get("price", 16.5))
        vix_chg = float(multi_asset.get("^VIX", {}).get("change_1d_pct", 0.0))
        tnx_chg = float(multi_asset.get("^TNX", {}).get("change_1d_pct", 0.0))
        dxy_chg = float(multi_asset.get("DX-Y.NYB", {}).get("change_1d_pct", 0.0))

        # VIX below 18 is supportive; VIX spike is negative
        vix_level_signal = float(np.tanh((19.5 - vix_level) / 6.0))
        vix_chg_signal = float(-np.tanh(vix_chg / 7.5))
        tnx_signal = float(-np.tanh(tnx_chg / 2.2))
        dxy_signal = float(-np.tanh(dxy_chg / 0.8))
        macro_score = float(
            np.clip(
                0.35 * vix_level_signal + 0.30 * vix_chg_signal + 0.20 * tnx_signal + 0.15 * dxy_signal,
                -1.0,
                1.0,
            )
        )

        # 5. Technical Structure & News Sentiment Factor
        tech_data = self.compute_technical_structure(daily_df, float(session_info.get("current_price", 190.0)))
        news_sentiment = self.score_news_sentiment(news_items)
        tech_score = float(np.clip(0.72 * tech_data["technical_score"] + 0.28 * news_sentiment["sentiment_score"], -1.0, 1.0))

        scores = {
            "whale_institutional": round(self._finite_score(whale_score), 4),
            "overnight_premarket": round(self._finite_score(overnight_score), 4),
            "sector_peers": round(self._finite_score(sector_score), 4),
            "macro_regime": round(self._finite_score(macro_score), 4),
            "technical_sentiment": round(self._finite_score(tech_score), 4),
        }

        # Weighted composite score in [-1.0, +1.0]
        total_w = sum(abs(float(v)) for v in weights.values() if np.isfinite(float(v))) or 1.0
        composite = sum(
            scores[k] * (float(weights.get(k, 0.2)) / total_w)
            for k in scores
            if np.isfinite(float(weights.get(k, 0.2)))
        )
        composite = self._finite_score(composite)

        # Build detailed breakdown for UI and CLI
        factor_breakdown = [
            {
                "key": "whale_institutional",
                "name": "Whale, Institutional & Insider Flow",
                "score": scores["whale_institutional"],
                "weight": round(weights.get("whale_institutional", 0.28), 3),
                "weighted_contribution": round(scores["whale_institutional"] * weights.get("whale_institutional", 0.28), 4),
                "signal_label": self._score_to_label(scores["whale_institutional"]),
                "drivers": [
                    f"Block Accumulation/Distribution Ratio: ${whale_data['block_volume']['net_block_flow_B']:+.2f}B net flow ({whale_data['block_volume']['relative_volume_20d']:.2f}x RVOL)",
                    f"Top-10 Institutional 13F Net Change: {whale_data['institutional']['weighted_position_change_pct']:+.2f}% (${whale_data['institutional']['top_holders_total_value_B']:.1f}B held)",
                    f"Insider Form 4 Score: {whale_data['insider']['insider_score']:+.2f} ({whale_data['block_volume']['intraday_whale_sweeps_count']} intraday 15m whale sweeps)",
                ],
            },
            {
                "key": "overnight_premarket",
                "name": "Overnight & Extended-Hours Lead",
                "score": scores["overnight_premarket"],
                "weight": round(weights.get("overnight_premarket", 0.25), 3),
                "weighted_contribution": round(scores["overnight_premarket"] * weights.get("overnight_premarket", 0.25), 4),
                "signal_label": self._score_to_label(scores["overnight_premarket"]),
                "drivers": [
                    f"NVDA Extended/Overnight Delta: {ext_chg:+.2f}% (Session: {session_info.get('active_session', 'REGULAR')})",
                    f"Nasdaq-100 Futures (NQ=F): {nq_chg:+.2f}% | S&P 500 Futures (ES=F): {es_chg:+.2f}%",
                    f"TSMC Overnight Supply-Chain Proxy (TSM): {tsm_chg:+.2f}%",
                ],
            },
            {
                "key": "sector_peers",
                "name": "Semiconductor & AI Capex Peers",
                "score": scores["sector_peers"],
                "weight": round(weights.get("sector_peers", 0.20), 3),
                "weighted_contribution": round(scores["sector_peers"] * weights.get("sector_peers", 0.20), 4),
                "signal_label": self._score_to_label(scores["sector_peers"]),
                "drivers": [
                    f"Semiconductor ETF (SMH): 1D {smh_1d:+.2f}% | 5D {smh_5d:+.2f}%",
                    f"Direct GPU/ASIC Peers: AMD {amd_1d:+.2f}% | AVGO {avgo_1d:+.2f}%",
                    f"Hyperscaler AI Capex Proxy (MSFT): {msft_1d:+.2f}%",
                ],
            },
            {
                "key": "macro_regime",
                "name": "Macro & Volatility Regime",
                "score": scores["macro_regime"],
                "weight": round(weights.get("macro_regime", 0.12), 3),
                "weighted_contribution": round(scores["macro_regime"] * weights.get("macro_regime", 0.12), 4),
                "signal_label": self._score_to_label(scores["macro_regime"]),
                "drivers": [
                    f"CBOE VIX Index: {vix_level:.2f} ({vix_chg:+.2f}% 1D)",
                    f"10Y Treasury Yield (^TNX): {multi_asset.get('^TNX', {}).get('price', 4.25):.2f}% ({tnx_chg:+.2f}%)",
                    f"US Dollar Index (DXY): {multi_asset.get('DX-Y.NYB', {}).get('price', 104.0):.2f} ({dxy_chg:+.2f}%)",
                ],
            },
            {
                "key": "technical_sentiment",
                "name": "Technicals & News Sentiment",
                "score": scores["technical_sentiment"],
                "weight": round(weights.get("technical_sentiment", 0.15), 3),
                "weighted_contribution": round(scores["technical_sentiment"] * weights.get("technical_sentiment", 0.15), 4),
                "signal_label": self._score_to_label(scores["technical_sentiment"]),
                "drivers": [
                    f"RSI(14): {tech_data['rsi_14']:.1f} | MACD Hist: {tech_data['macd_hist']:+.3f}",
                    f"SMA20 (${tech_data['sma_20']:.2f}) & SMA50 (${tech_data['sma_50']:.2f}) Trend Structure",
                    f"News Sentiment Score: {news_sentiment['sentiment_score']:+.2f} ({news_sentiment['bullish_hits']} bullish / {news_sentiment['bearish_hits']} bearish cues)",
                ],
            },
        ]

        return {
            "composite_score": round(composite, 4),
            "composite_label": self._score_to_label(composite),
            "scores": scores,
            "breakdown": factor_breakdown,
            "technicals": tech_data,
            "news_sentiment": news_sentiment,
        }

    @staticmethod
    def compute_causal_technical_score(
        closes_arr: np.ndarray,
        highs_arr: np.ndarray,
        lows_arr: np.ndarray,
        current_price: float | None = None,
    ) -> Dict[str, float]:
        """
        Shared causal technical indicator & sentiment score calculation used identically by
        both historical walk-forward calibration and live inference (guaranteeing +1.00 train-serve parity
        and scale invariance across NVDA's 5-year $11.23–$239.24 split-adjusted price range).
        """
        n = len(closes_arr)
        c = float(current_price if current_price is not None else (closes_arr[-1] if n > 0 else 190.0))
        if n < 5:
            return {
                "technical_score": 0.0,
                "rsi_14": 50.0,
                "macd_line": 0.0,
                "macd_signal": 0.0,
                "macd_hist": 0.0,
                "sma_20": c,
                "sma_50": c,
                "atr_14": max(0.03 * c, 1e-4),
            }

        # Use trailing window up to 65 bars for fast, exact causal indicator computation
        win = min(n, 65)
        c_s = pd.Series(closes_arr[-win:], dtype=float)
        h_s = pd.Series(highs_arr[-win:], dtype=float)
        l_s = pd.Series(lows_arr[-win:], dtype=float)

        # RSI(14)
        delta = c_s.diff()
        gain = delta.clip(lower=0.0).rolling(14, min_periods=1).mean()
        loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=1).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi_series = 100.0 - (100.0 / (1.0 + rs))
        rsi_14 = float(rsi_series.iloc[-1]) if not np.isnan(rsi_series.iloc[-1]) else 50.0

        # MACD (12, 26, 9)
        ema12 = c_s.ewm(span=12, adjust=False).mean()
        ema26 = c_s.ewm(span=26, adjust=False).mean()
        macd_line_s = ema12 - ema26
        macd_sig_s = macd_line_s.ewm(span=9, adjust=False).mean()
        macd_line_val = float(macd_line_s.iloc[-1])
        macd_sig_val = float(macd_sig_s.iloc[-1])
        macd_hist = float(macd_line_val - macd_sig_val)

        # Moving Averages
        sma_20 = float(c_s.tail(20).mean())
        sma_50 = float(c_s.tail(50).mean()) if len(c_s) >= 20 else sma_20

        # ATR(14) with scale-invariant relative floor (0.5% of price instead of hardcoded $1.00)
        prev_c = c_s.shift(1)
        tr = pd.concat(
            [(h_s - l_s), (h_s - prev_c).abs(), (l_s - prev_c).abs()],
            axis=1,
        ).max(axis=1)
        atr_floor = max(0.005 * c, 1e-4)
        atr_14 = max(float(tr.tail(14).mean() or (c * 0.03)), atr_floor)

        trend_sig = np.tanh(((c - sma_20) / atr_14) * 0.5) + 0.5 * np.tanh(
            ((sma_20 - sma_50) / atr_14) * 0.5
        )
        macd_sig_norm = np.tanh(macd_hist / max(atr_14 * 0.25, 0.00125 * c, 1e-5))
        if rsi_14 < 38.0:
            rsi_sig = (38.0 - rsi_14) / 25.0
        elif rsi_14 > 72.0:
            rsi_sig = -(rsi_14 - 72.0) / 25.0
        else:
            rsi_sig = (rsi_14 - 50.0) / 45.0

        tech_score = float(np.clip(0.45 * trend_sig + 0.35 * macd_sig_norm + 0.20 * rsi_sig, -1.0, 1.0))
        if not np.isfinite(tech_score):
            tech_score = 0.0
        return {
            "technical_score": tech_score,
            "rsi_14": rsi_14,
            "macd_line": macd_line_val,
            "macd_signal": macd_sig_val,
            "macd_hist": macd_hist,
            "sma_20": sma_20,
            "sma_50": sma_50,
            "atr_14": atr_14,
        }

    def compute_technical_structure(self, daily_df: pd.DataFrame, current_price: float) -> Dict[str, Any]:
        """Calculates RSI, MACD, ATR, Bollinger Bands, Volume Profile HVNs, and Support/Resistance levels."""
        # Drop bars with non-finite / non-positive closes so NaN cannot leak into indicators
        if daily_df is not None and not daily_df.empty and "Close" in daily_df.columns:
            _close_num = pd.to_numeric(daily_df["Close"], errors="coerce")
            daily_df = daily_df[np.isfinite(_close_num) & (_close_num > 0)]
        if daily_df is None or daily_df.empty or len(daily_df) < 20:
            return {
                "technical_score": 0.0,
                "rsi_14": 50.0,
                "macd_line": 0.0,
                "macd_signal": 0.0,
                "macd_hist": 0.0,
                "sma_20": round(current_price * 0.985, 2),
                "sma_50": round(current_price * 0.955, 2),
                "bb_upper": round(current_price * 1.06, 2),
                "bb_lower": round(current_price * 0.94, 2),
                "atr_14": round(current_price * 0.032, 2),
                "daily_volatility": 0.028,
                "annualized_volatility": 0.44,
                "volume_poc": round(current_price * 0.97, 2),
                "support_volume_poc": round(current_price * 0.97, 2),
                "support_levels": [round(current_price * 0.97, 2), round(current_price * 0.94, 2), round(current_price * 0.91, 2)],
                "resistance_levels": [round(current_price * 1.03, 2), round(current_price * 1.06, 2), round(current_price * 1.10, 2)],
                "fib_382": round(current_price * 0.968, 2),
                "fib_618": round(current_price * 0.942, 2),
            }

        closes = daily_df["Close"].astype(float)
        highs = daily_df["High"].astype(float)
        lows = daily_df["Low"].astype(float)
        vols = daily_df["Volume"].astype(float).fillna(0.0)

        core = self.compute_causal_technical_score(
            closes.values, highs.values, lows.values, current_price=current_price
        )
        rsi_14 = core["rsi_14"]
        macd_line_val = core["macd_line"]
        macd_sig_val = core["macd_signal"]
        macd_hist = core["macd_hist"]
        sma_20 = core["sma_20"]
        sma_50 = core["sma_50"]
        atr_14 = core["atr_14"]
        tech_score = core["technical_score"]

        std_20 = float(closes.tail(20).std() or (current_price * 0.025))
        bb_upper = sma_20 + 2.0 * std_20
        bb_lower = sma_20 - 2.0 * std_20

        # Realized volatility (RiskMetrics EWMA blended with 30-day sample std)
        safe_closes = closes.where(np.isfinite(closes) & (closes > 0))
        log_rets = np.log(safe_closes / safe_closes.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
        daily_vol = self._blend_ewma_sample_vol(log_rets.values, fallback=0.028)
        ann_vol = daily_vol * np.sqrt(252.0)

        # Volume Profile Point of Control (POC) & High Volume Nodes over last 45 trading days
        lookback = min(len(daily_df), 45)
        sub_c = closes.tail(lookback).values
        sub_v = vols.tail(lookback).values
        hist_v, bin_edges = np.histogram(sub_c, bins=16, weights=sub_v)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        poc_idx = int(np.argmax(hist_v))
        volume_poc = float(bin_centers[poc_idx])

        # Also identify the strongest Volume Profile node strictly below current_price for support anchoring
        below_mask = bin_centers < current_price * 0.995
        if np.any(below_mask):
            below_centers = bin_centers[below_mask]
            below_weights = hist_v[below_mask]
            support_volume_poc = float(below_centers[int(np.argmax(below_weights))])
        else:
            support_volume_poc = float(current_price - 0.95 * atr_14)

        # 30-day Swing High / Low & Fibonacci retracements
        swing_high_30 = float(highs.tail(30).max())
        swing_low_30 = float(lows.tail(30).min())
        swing_range = max(swing_high_30 - swing_low_30, atr_14 * 2.0)
        fib_382 = swing_high_30 - 0.382 * swing_range
        fib_500 = swing_high_30 - 0.500 * swing_range
        fib_618 = swing_high_30 - 0.618 * swing_range

        # Build sorted support levels strictly below current_price and resistance levels above current_price
        candidate_supports = [
            sma_20,
            sma_50,
            bb_lower,
            support_volume_poc,
            fib_382,
            fib_500,
            fib_618,
            swing_low_30,
            current_price - 0.85 * atr_14,
            current_price - 1.65 * atr_14,
            current_price - 2.40 * atr_14,
        ]
        if volume_poc < current_price * 0.998:
            candidate_supports.append(volume_poc)

        supports_below = sorted(
            {round(p, 2) for p in candidate_supports if p < current_price * 0.998},
            reverse=True,
        )
        # Filter so levels are spaced by at least ~0.8%
        filtered_supports: List[float] = []
        for s in supports_below:
            if not filtered_supports or (filtered_supports[-1] - s) / max(current_price, 1e-4) >= 0.008:
                filtered_supports.append(s)
        if len(filtered_supports) < 3:
            filtered_supports = [
                round(current_price - 0.9 * atr_14, 2),
                round(current_price - 1.8 * atr_14, 2),
                round(current_price - 2.7 * atr_14, 2),
            ]

        candidate_resistances = [
            sma_20,
            bb_upper,
            swing_high_30,
            current_price + 1.0 * atr_14,
            current_price + 2.0 * atr_14,
            current_price + 3.0 * atr_14,
        ]
        if volume_poc > current_price * 1.002:
            candidate_resistances.append(volume_poc)

        resistances_above = sorted(
            {round(p, 2) for p in candidate_resistances if p > current_price * 1.002}
        )
        filtered_resistances: List[float] = []
        for r in resistances_above:
            if not filtered_resistances or (r - filtered_resistances[-1]) / max(current_price, 1e-4) >= 0.008:
                filtered_resistances.append(r)
        if len(filtered_resistances) < 3:
            filtered_resistances = [
                round(current_price + 1.1 * atr_14, 2),
                round(current_price + 2.2 * atr_14, 2),
                round(current_price + 3.4 * atr_14, 2),
            ]

        return {
            "technical_score": round(self._finite_score(tech_score), 4),
            "rsi_14": round(rsi_14, 2),
            "macd_line": round(macd_line_val, 3),
            "macd_signal": round(macd_sig_val, 3),
            "macd_hist": round(macd_hist, 3),
            "sma_20": round(sma_20, 2),
            "sma_50": round(sma_50, 2),
            "bb_upper": round(bb_upper, 2),
            "bb_lower": round(bb_lower, 2),
            "atr_14": round(atr_14, 2),
            "daily_volatility": round(daily_vol, 4),
            "annualized_volatility": round(ann_vol, 4),
            "volume_poc": round(volume_poc, 2),
            "support_volume_poc": round(support_volume_poc, 2),
            "swing_high_30d": round(swing_high_30, 2),
            "swing_low_30d": round(swing_low_30, 2),
            "fib_382": round(fib_382, 2),
            "fib_500": round(fib_500, 2),
            "fib_618": round(fib_618, 2),
            "support_levels": filtered_supports[:4],
            "resistance_levels": filtered_resistances[:4],
        }

    @staticmethod
    def _blend_ewma_sample_vol(log_rets: np.ndarray, fallback: float = 0.028) -> float:
        """
        50/50 blend of RiskMetrics EWMA (lambda = 0.94) daily volatility and the trailing 30-day
        sample standard deviation of log returns. Guarded against NaN / empty / zero inputs.
        """
        rets = np.asarray(log_rets, dtype=float)
        rets = rets[np.isfinite(rets)]
        if len(rets) < 2:
            return float(fallback)

        # Trailing 30-day sample std (ddof=1, matching pandas .std())
        tail = rets[-30:]
        sample_vol = float(np.std(tail, ddof=1)) if len(tail) >= 2 else float("nan")

        # RiskMetrics EWMA recursion seeded with the variance of the first (up to) 20 returns
        warm = rets[: min(20, len(rets))]
        ewma_var = float(np.var(warm)) if len(warm) > 2 else float(fallback) ** 2
        for r in rets:
            ewma_var = 0.94 * ewma_var + 0.06 * float(r) ** 2
        ewma_vol = float(np.sqrt(ewma_var)) if ewma_var > 0 else float("nan")

        valid = [v for v in (ewma_vol, sample_vol) if np.isfinite(v) and v > 0]
        if not valid:
            return float(fallback)
        return float(np.mean(valid))

    @staticmethod
    def _finite_score(value: Any) -> float:
        """Coerces a factor score to a finite float clipped to [-1.0, 1.0] (NaN / inf -> 0.0)."""
        try:
            v = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not np.isfinite(v):
            return 0.0
        return float(np.clip(v, -1.0, 1.0))

    @staticmethod
    def score_news_sentiment(news_items: List[Dict[str, str]]) -> Dict[str, Any]:
        if not news_items:
            return {"sentiment_score": 0.0, "bullish_hits": 0, "bearish_hits": 0, "scored_articles": []}

        bull_total = 0
        bear_total = 0
        scored_articles = []

        for item in news_items:
            text = f"{item.get('title', '')} {item.get('summary', '')}".lower()
            tokens = [t.strip(".,!?:;()[]\"'") for t in text.split()]
            b_pos = sum(1 for t in tokens if t in BULLISH_TERMS)
            b_neg = sum(1 for t in tokens if t in BEARISH_TERMS)
            bull_total += b_pos
            bear_total += b_neg
            art_score = float(np.clip((b_pos - b_neg) / max(b_pos + b_neg, 2), -1.0, 1.0))
            scored_articles.append(
                {
                    "title": item.get("title", ""),
                    "provider": item.get("provider", ""),
                    "pub_date": item.get("pub_date", ""),
                    "score": round(art_score, 2),
                }
            )

        denom = max(bull_total + bear_total, 4)
        score = float(np.clip((bull_total - bear_total) / denom, -1.0, 1.0))
        return {
            "sentiment_score": round(score, 4),
            "bullish_hits": bull_total,
            "bearish_hits": bear_total,
            "scored_articles": scored_articles[:6],
        }

    @staticmethod
    def _score_to_label(score: float) -> str:
        if score >= 0.35:
            return "STRONG BULLISH"
        if score >= 0.10:
            return "MODERATE BULLISH"
        if score <= -0.35:
            return "STRONG BEARISH"
        if score <= -0.10:
            return "MODERATE BEARISH"
        return "NEUTRAL / BALANCED"
