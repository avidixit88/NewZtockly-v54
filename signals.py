from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple, List
import pandas as pd
import numpy as np
import math

from indicators import (
    vwap as calc_vwap,
    session_vwap as calc_session_vwap,
    atr as calc_atr,
    ema as calc_ema,
    adx as calc_adx,
    rolling_swing_lows,
    rolling_swing_highs,
    detect_fvg,
    find_order_block,
    find_breaker_block,
    in_zone,
)
from sessions import classify_session, classify_liquidity_phase


def _cap_score(x: float | int | None) -> int:
    """Scores are treated as 0..100 for UI + alerting.

    The internal point system can temporarily exceed 100 when multiple features
    stack or when ATR normalization scales up. We cap here so the UI never
    shows impossible percentages (e.g., 113%).
    """
    try:
        if x is None:
            return 0
        return int(np.clip(float(x), 0.0, 100.0))
    except Exception:
        return 0


@dataclass
class SignalResult:
    symbol: str
    bias: str                      # "LONG", "SHORT", "NEUTRAL"
    setup_score: int               # 0..100 (calibrated)
    reason: str
    entry: Optional[float]
    stop: Optional[float]
    target_1r: Optional[float]
    target_2r: Optional[float]
    last_price: Optional[float]
    timestamp: Optional[pd.Timestamp]
    session: str                   # OPENING/MIDDAY/POWER/PREMARKET/AFTERHOURS/OFF
    extras: Dict[str, Any]


# ---------------------------
# SWING / Intraday-Swing (structure-first) signal family
# ---------------------------

def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample intraday OHLCV to a higher timeframe without additional API calls.

    We use this for Swing alerts so we don't add extra Alpha Vantage calls.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    if not isinstance(df.index, pd.DatetimeIndex):
        return df.copy()
    out = (
        df[["open", "high", "low", "close", "volume"]]
        .resample(rule)
        .agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        })
        .dropna()
    )
    return out


def compute_swing_signal(
    symbol: str,
    ohlcv: pd.DataFrame,
    rsi5: pd.Series,
    rsi14: pd.Series,
    macd_hist: pd.Series,
    *,
    interval: str = "1min",
    pro_mode: bool = False,
    # Time filters
    allow_opening: bool = True,
    allow_midday: bool = True,
    allow_power: bool = True,
    allow_premarket: bool = False,
    allow_afterhours: bool = False,
    use_last_closed_only: bool = False,
    bar_closed_guard: bool = True,
    # Shared options
    vwap_logic: str = "session",
    session_vwap_include_premarket: bool = False,
    fib_lookback_bars: int = 240,
    orb_minutes: int = 15,
    liquidity_weighting: float = 0.55,
    target_atr_pct: float | None = None,
) -> SignalResult:
    """SWING v2 — HTF dip-buy positioning with 5m confirmation (CONFIRM-only emails).

    Design principles:
      - SWING is a *positioning* engine (define cheap-risk buy zones) not an execution engine.
      - Use HTF structure (30m derived from intraday bars) to define the impulse leg and retrace band.
      - Stages:
          STALK   : candidate is valid; waiting for price to enter the buy zone
          BUY ZONE: price has entered the retrace band; waiting for confirmation
          CONFIRM : 5m confirmation (2-of-3); actionable (email is sent on CONFIRM only)
      - Streamlit safety: extras contain primitives only (no dict/list objects).
    """
    # -------------------------
    # Basic guards
    # -------------------------
    if ohlcv is None or ohlcv.empty or len(ohlcv) < 120:
        return SignalResult(
            symbol, "CHOP", 0, "Not enough data",
            None, None, None, None,
            None, None, "OFF",
            {"family": "SWING", "stage": "OFF", "swing_stage": "OFF"}
        )

    df = ohlcv.copy()
    if use_last_closed_only and len(df) >= 2:
        df = df.iloc[:-1].copy()

    last_ts = df.index[-1] if isinstance(df.index, pd.DatetimeIndex) else None
    last_price = float(df["close"].iloc[-1])

    # -------------------------
    # Session gating (respects allowed_sessions toggles)
    # -------------------------
    try:
        sess = classify_session(
            last_ts,
            allow_opening=allow_opening,
            allow_midday=allow_midday,
            allow_power=allow_power,
            allow_premarket=allow_premarket,
            allow_afterhours=allow_afterhours,
        )
    except Exception:
        sess = "OFF"

    if sess == "OFF":
        return SignalResult(
            symbol, "CHOP", 0, "Outside allowed session",
            None, None, None, None,
            last_price, last_ts, "OFF",
            {"family": "SWING", "stage": "OFF", "swing_stage": "OFF"}
        )

    # -------------------------
    # HTF (30m) context — derived via resample (no extra API call)
    #   - When running 5m, resampling preserves your interval choice.
    # -------------------------
    htf = _resample_ohlcv(df, "30T").tail(5 * 13 * 10).copy()  # ~10 trading days of 30m bars
    if len(htf) < 60:
        return SignalResult(
            symbol, "CHOP", 0, "Not enough HTF bars",
            None, None, None, None,
            last_price, last_ts, sess,
            {"family": "SWING", "stage": "OFF", "swing_stage": "OFF"}
        )

    # Core HTF measures
    htf["ema20"] = calc_ema(htf["close"], 20)
    htf["ema50"] = calc_ema(htf["close"], 50)
    htf["atr"] = calc_atr(htf, 14)

    atr30 = float(htf["atr"].iloc[-1]) if np.isfinite(htf["atr"].iloc[-1]) else float(calc_atr(df, 14).iloc[-1])
    atr30 = atr30 if np.isfinite(atr30) and atr30 > 0 else max(1e-9, float(df["high"].tail(30).max() - df["low"].tail(30).min()) / 30.0)

    # HTF VWAP proxy (cumulative on HTF bars)
    try:
        htf_vwap = calc_vwap(htf).iloc[-1]
        htf_vwap = float(htf_vwap) if np.isfinite(htf_vwap) else None
    except Exception:
        htf_vwap = None

    # -------------------------
    # HTF pivot structure
    # -------------------------
    is_low = rolling_swing_lows(htf["low"], left=3, right=3)
    is_high = rolling_swing_highs(htf["high"], left=3, right=3)

    pivot_lows = htf.loc[is_low]
    pivot_highs = htf.loc[is_high]

    if len(pivot_lows) < 2 or len(pivot_highs) < 2:
        return SignalResult(
            symbol, "CHOP", 0, "Awaiting structure",
            None, None, None, None,
            last_price, last_ts, sess,
            {"family": "SWING", "stage": "PRE", "swing_stage": "STALK"}
        )

    last_low = float(pivot_lows["low"].iloc[-1])
    prev_low = float(pivot_lows["low"].iloc[-2])
    last_high = float(pivot_highs["high"].iloc[-1])
    prev_high = float(pivot_highs["high"].iloc[-2])

    uptrend = (last_high > prev_high) and (last_low >= prev_low)
    downtrend = (last_low < prev_low) and (last_high <= prev_high)

    if not uptrend and not downtrend:
        return SignalResult(
            symbol, "CHOP", 0, "CHOP (HTF trend unclear)",
            None, None, None, None,
            last_price, last_ts, sess,
            {"family": "SWING", "stage": "PRE", "swing_stage": "STALK"}
        )

    bias = "LONG" if uptrend else "SHORT"

    # -------------------------
    # Trend lock score (0..5)
    # -------------------------
    tl = 0
    # (1) EMA stack
    ema20 = float(htf["ema20"].iloc[-1]) if np.isfinite(htf["ema20"].iloc[-1]) else None
    ema50 = float(htf["ema50"].iloc[-1]) if np.isfinite(htf["ema50"].iloc[-1]) else None
    if ema20 is not None and ema50 is not None:
        if bias == "LONG" and ema20 >= ema50:
            tl += 1
        if bias == "SHORT" and ema20 <= ema50:
            tl += 1
    # (2) Price vs EMA20
    if ema20 is not None:
        if bias == "LONG" and float(htf["close"].iloc[-1]) >= ema20:
            tl += 1
        if bias == "SHORT" and float(htf["close"].iloc[-1]) <= ema20:
            tl += 1
    # (3) HTF VWAP alignment
    if htf_vwap is not None:
        if bias == "LONG" and float(htf["close"].iloc[-1]) >= htf_vwap:
            tl += 1
        if bias == "SHORT" and float(htf["close"].iloc[-1]) <= htf_vwap:
            tl += 1
    # (4) Structure confirmation
    tl += 1  # uptrend/downtrend already established
    # (5) DI spread proxy via candle range expansion in trend direction (robust, no extra indicators)
    # A small boost if the last HTF candle expanded in the trend direction.
    last_htf = htf.iloc[-1]
    if bias == "LONG" and float(last_htf["close"]) >= float(last_htf["open"]):
        tl += 1
    if bias == "SHORT" and float(last_htf["close"]) <= float(last_htf["open"]):
        tl += 1
    trend_lock_score = int(max(0, min(5, tl)))

    if trend_lock_score < 2:
        return SignalResult(
            symbol, bias, 0, "WATCH - Trend not locked",
            None, None, None, None,
            last_price, last_ts, sess,
            {"family": "SWING", "stage": "PRE", "swing_stage": "STALK", "trend_lock_score": trend_lock_score}
        )

    # -------------------------
    # Define impulse leg from HTF pivots
    # -------------------------
    # Build ordered pivot list
    piv = []
    for ts, row in pivot_lows.tail(12).iterrows():
        piv.append((ts, "L", float(row["low"])))
    for ts, row in pivot_highs.tail(12).iterrows():
        piv.append((ts, "H", float(row["high"])))
    piv.sort(key=lambda x: x[0])

    impulse_start = None
    impulse_end = None
    # Scan from the end to find the latest complete impulse in the trend direction.
    if bias == "LONG":
        # need L then later H
        for i in range(len(piv) - 1, 0, -1):
            if piv[i][1] == "H":
                # find prior L
                for j in range(i - 1, -1, -1):
                    if piv[j][1] == "L":
                        impulse_start = piv[j][2]
                        impulse_end = piv[i][2]
                        break
            if impulse_start is not None:
                break
    else:
        # need H then later L
        for i in range(len(piv) - 1, 0, -1):
            if piv[i][1] == "L":
                for j in range(i - 1, -1, -1):
                    if piv[j][1] == "H":
                        impulse_start = piv[j][2]
                        impulse_end = piv[i][2]
                        break
            if impulse_start is not None:
                break

    if impulse_start is None or impulse_end is None:
        return SignalResult(
            symbol, bias, 0, "WATCH - Awaiting impulse leg",
            None, None, None, None,
            last_price, last_ts, sess,
            {"family": "SWING", "stage": "PRE", "swing_stage": "STALK", "trend_lock_score": trend_lock_score}
        )

    impulse_range = abs(impulse_end - impulse_start)
    if not np.isfinite(impulse_range) or impulse_range < 1.2 * atr30:
        return SignalResult(
            symbol, bias, 0, "WATCH - Impulse too small",
            None, None, None, None,
            last_price, last_ts, sess,
            {
                "family": "SWING",
                "stage": "PRE",
                "swing_stage": "STALK",
                "trend_lock_score": trend_lock_score,
                "impulse_start": float(impulse_start),
                "impulse_end": float(impulse_end),
                "retrace_mode": "pivot-leg",
            }
        )

    # -------------------------
    # Retrace band (38.2%..61.8%) + sweet spot 50%
    # -------------------------
    if bias == "LONG":
        # Retrace from impulse_end downwards
        pb1 = float(impulse_end - 0.382 * impulse_range)
        pb2 = float(impulse_end - 0.618 * impulse_range)
        band_high = max(pb1, pb2)
        band_low = min(pb1, pb2)
        retrace_pct = 100.0 * max(0.0, min(1.0, (impulse_end - last_price) / impulse_range))
        invalidated = last_price < (impulse_start - 0.10 * atr30)
    else:
        pb1 = float(impulse_end + 0.382 * impulse_range)
        pb2 = float(impulse_end + 0.618 * impulse_range)
        band_high = max(pb1, pb2)
        band_low = min(pb1, pb2)
        retrace_pct = 100.0 * max(0.0, min(1.0, (last_price - impulse_end) / impulse_range))
        invalidated = last_price > (impulse_start + 0.10 * atr30)

    if invalidated:
        return SignalResult(
            symbol, bias, 0, "Invalidated (broke impulse start)",
            None, None, None, None,
            last_price, last_ts, sess,
            {
                "family": "SWING",
                "stage": "PRE",
                "swing_stage": "FAIL",
                "trend_lock_score": trend_lock_score,
                "impulse_start": float(impulse_start),
                "impulse_end": float(impulse_end),
                "retrace_pct": float(retrace_pct),
                "pb1": float(band_low),
                "pb2": float(band_high),
                "retrace_mode": "pivot-leg",
            }
        )

    # Pullback quality (0..6)
    # - 6 if in band & near 50% retrace; lower if shallow/deep or outside.
    target_retrace = 0.50
    if bias == "LONG":
        retr = (impulse_end - last_price) / impulse_range
    else:
        retr = (last_price - impulse_end) / impulse_range
    retr = float(retr) if np.isfinite(retr) else 0.0
    pb_in_band = (last_price >= band_low) and (last_price <= band_high)
    dist_to_mid = abs(retr - target_retrace)
    pbq = 0
    pbq_reasons = []
    if pb_in_band:
        pbq = 4
        pbq_reasons.append("In band")
        if dist_to_mid <= 0.08:
            pbq += 2
            pbq_reasons.append("Near 50%")
        elif dist_to_mid <= 0.14:
            pbq += 1
            pbq_reasons.append("Near mid")
    else:
        # shallow pullback
        if retr < 0.30:
            pbq = 1
            pbq_reasons.append("Too shallow")
        # deep pullback
        elif retr > 0.75:
            pbq = 1
            pbq_reasons.append("Too deep")
        else:
            pbq = 2
            pbq_reasons.append("Approaching band")

    pullback_quality = int(max(0, min(6, pbq)))

    # -------------------------
    # Confluence (capped)
    # -------------------------
    confluences = []
    conf_n = 0
    tol = 0.25 * atr30

    # (1) HTF VWAP overlap
    if htf_vwap is not None and (band_low - tol) <= htf_vwap <= (band_high + tol):
        conf_n += 1
        confluences.append("HTF VWAP")

    # (2) Prior day levels from intraday df
    try:
        if isinstance(df.index, pd.DatetimeIndex):
            d = df.copy()
            # Use last completed date
            last_date = d.index[-1].date()
            prev_days = sorted({x.date() for x in d.index if x.date() < last_date})
            if prev_days:
                pd_date = prev_days[-1]
                d_prev = d[d.index.date == pd_date]
                if len(d_prev) >= 5:
                    pdh = float(d_prev["high"].max())
                    pdl = float(d_prev["low"].min())
                    pdo = float(d_prev["open"].iloc[0])
                    for name, lvl in [("PDH", pdh), ("PDL", pdl), ("PDO", pdo)]:
                        if (band_low - tol) <= lvl <= (band_high + tol):
                            conf_n += 1
                            confluences.append(name)
    except Exception:
        pass

    # (3) Pivot cluster overlap (nearest prior pivot opposite side)
    try:
        # nearest HTF pivot level near band center
        band_mid = (band_low + band_high) / 2.0
        # use recent pivot highs/lows levels
        levels = []
        levels += [float(x) for x in pivot_highs["high"].tail(8).values]
        levels += [float(x) for x in pivot_lows["low"].tail(8).values]
        if levels:
            closest = min(levels, key=lambda x: abs(x - band_mid))
            if abs(closest - band_mid) <= tol:
                conf_n += 1
                confluences.append("HTF Pivot")
    except Exception:
        pass

    confluence_count = int(min(3, conf_n))
    confluences_str = ", ".join(confluences[:6]) if confluences else ""

    # -------------------------
    # Stage determination: STALK / BUY ZONE / CONFIRM
    # -------------------------
    stage = "STALK"
    entry_trigger_reason = ""
    # Zone entry check (within band OR within proximity)
    prox = 0.20 * atr30
    in_zone_now = (last_price >= (band_low - prox)) and (last_price <= (band_high + prox))
    if in_zone_now:
        stage = "BUY ZONE"

    # Confirmation checks on execution timeframe (df assumed to match selected interval, usually 5m)
    # We only allow confirm if we have a recent zone touch.
    recent = df.tail(20).copy()
    touched = False
    if bias == "LONG":
        touched = float(recent["low"].min()) <= (band_high + prox)
    else:
        touched = float(recent["high"].max()) >= (band_low - prox)

    # Compute 5m ATR for stop sizing
    atr5 = float(calc_atr(df, 14).iloc[-1]) if len(df) >= 20 else atr30
    atr5 = atr5 if np.isfinite(atr5) and atr5 > 0 else atr30

    # Confirm rules (2-of-3)
    confirm_hits = 0
    confirm_reasons = []

    # (1) Reclaim VWAP after zone touch
    vwap_s = None
    try:
        vwap_s = calc_session_vwap(df).iloc[-1]
        vwap_s = float(vwap_s) if np.isfinite(vwap_s) else None
    except Exception:
        vwap_s = None

    if touched and vwap_s is not None and len(df) >= 2:
        prev_close = float(df["close"].iloc[-2])
        cur_close = float(df["close"].iloc[-1])
        if bias == "LONG" and prev_close < vwap_s <= cur_close:
            confirm_hits += 1
            confirm_reasons.append("VWAP reclaim")
        if bias == "SHORT" and prev_close > vwap_s >= cur_close:
            confirm_hits += 1
            confirm_reasons.append("VWAP reject")

    # (2) Two-candle reversal (robust)
    if touched and len(df) >= 3:
        c1 = df.iloc[-2]
        c2 = df.iloc[-1]
        if bias == "LONG":
            if float(c1["close"]) < float(c1["open"]) and float(c2["close"]) > float(c2["open"]) and float(c2["close"]) > float(c1["high"]):
                confirm_hits += 1
                confirm_reasons.append("2-bar reversal")
        else:
            if float(c1["close"]) > float(c1["open"]) and float(c2["close"]) < float(c2["open"]) and float(c2["close"]) < float(c1["low"]):
                confirm_hits += 1
                confirm_reasons.append("2-bar reversal")

    # (3) RSI regime cross (compute from provided rsi14 if aligned; else compute on df closes)
    rsi_now = None
    rsi_prev = None
    try:
        if rsi14 is not None and len(rsi14) >= len(df):
            rsi_now = float(rsi14.iloc[-1])
            rsi_prev = float(rsi14.iloc[-2]) if len(rsi14) >= 2 else None
        else:
            # lightweight recompute using calc_rsi provided by engine (if available) is outside this module
            # so we compute locally here
            closes = df["close"].astype(float)
            delta = closes.diff()
            up = delta.clip(lower=0).rolling(14).mean()
            down = (-delta.clip(upper=0)).rolling(14).mean()
            rs = up / down.replace(0, np.nan)
            rsi_series = 100 - (100 / (1 + rs))
            rsi_now = float(rsi_series.iloc[-1])
            rsi_prev = float(rsi_series.iloc[-2]) if len(rsi_series) >= 2 else None
    except Exception:
        rsi_now = None
        rsi_prev = None

    if touched and rsi_now is not None and rsi_prev is not None:
        if bias == "LONG" and (rsi_prev < 50 <= rsi_now):
            confirm_hits += 1
            confirm_reasons.append("RSI reclaim")
        if bias == "SHORT" and (rsi_prev > 50 >= rsi_now):
            confirm_hits += 1
            confirm_reasons.append("RSI roll")

    confirmed = touched and (confirm_hits >= 2)

    # -------------------------
    # Score (0..100) — optimized for entry quality
    # -------------------------
    score = 0
    score += 10 * trend_lock_score  # 0..50
    if impulse_range >= 2.0 * atr30:
        score += 8
    if impulse_range >= 3.0 * atr30:
        score += 6  # stack a bit more for bigger displacement
    # Pullback quality boost
    if pullback_quality > 2:
        score += 12 * (pullback_quality - 2)  # max +48
    # Confluence
    score += 8 * confluence_count  # max +24
    # Stage boosts
    if stage == "BUY ZONE":
        score += 10
    if confirmed:
        score += 18
    # Penalties
    actionable = (confluence_count >= 1) and (pullback_quality >= 2)
    if not actionable:
        score -= 8
    # Character ok: avoid over-extended RSI > 80 longs / <20 shorts
    character_ok = True
    if rsi_now is not None:
        if bias == "LONG" and rsi_now > 80:
            character_ok = False
        if bias == "SHORT" and rsi_now < 20:
            character_ok = False
    if not character_ok:
        score -= 20

    score = int(_cap_score(score))

    # -------------------------
    # Entry / stop / targets (only actionable on CONFIRM)
    # -------------------------
    entry = None
    stop = None
    tp0 = None
    tp1 = None

    # TP0 preference: mean-reversion to session VWAP if available; else impulse end
    if vwap_s is not None and np.isfinite(vwap_s):
        tp0 = float(vwap_s)
    else:
        tp0 = float(impulse_end)

    tp1 = float(impulse_end) if bias == "LONG" else float(impulse_end)

    if confirmed:
        stage = "CONFIRM"
        entry_trigger_reason = ", ".join(confirm_reasons)
        entry = last_price
        if bias == "LONG":
            stop = float(band_low - 0.25 * atr5)
        else:
            stop = float(band_high + 0.25 * atr5)

        # Ensure targets are in the correct direction for R-multiples
        if bias == "LONG":
            tp0 = max(tp0, entry + 0.5 * atr5)
            tp1 = max(tp1, entry + 1.0 * atr5)
        else:
            tp0 = min(tp0, entry - 0.5 * atr5)
            tp1 = min(tp1, entry - 1.0 * atr5)

        return SignalResult(
            symbol,
            bias,
            score,
            "CONFIRM - Dip-buy confirmed",
            float(entry),
            float(stop),
            float(tp0),
            float(tp1),
            last_price,
            last_ts,
            sess,
            {
                "family": "SWING",
                "stage": "CONFIRMED",
                "swing_stage": "CONFIRM",
                "trend_lock_score": trend_lock_score,
                "retrace_pct": float(retrace_pct),
                "impulse_start": float(impulse_start),
                "impulse_end": float(impulse_end),
                "retrace_mode": "pivot-leg",
                "pullback_quality": pullback_quality,
                "pullback_quality_reasons": "; ".join(pbq_reasons),
                "confluence_count": confluence_count,
                "confluences": confluences_str,
                "pb1": float(band_low),
                "pb2": float(band_high),
                "pullback_band": [float(band_low), float(band_high)],
                "entry_zone": f"{band_low:.4f}–{band_high:.4f}",
                "entry_trigger_reason": entry_trigger_reason,
            }
        )

    # Not confirmed yet (no email)
    why = "WATCH - Trend locked, awaiting zone entry"
    if stage == "BUY ZONE":
        why = "SETUP - In buy zone, awaiting confirmation"
    return SignalResult(
        symbol,
        bias,
        score,
        why,
        None,
        None,
        None,
        None,
        last_price,
        last_ts,
        sess,
        {
            "family": "SWING",
            "stage": "PRE",
            "swing_stage": stage,
            "trend_lock_score": trend_lock_score,
            "retrace_pct": float(retrace_pct),
            "impulse_start": float(impulse_start),
            "impulse_end": float(impulse_end),
            "retrace_mode": "pivot-leg",
            "pullback_quality": pullback_quality,
            "pullback_quality_reasons": "; ".join(pbq_reasons),
            "confluence_count": confluence_count,
            "confluences": confluences_str,
            "pb1": float(band_low),
            "pb2": float(band_high),
            "pullback_band": [float(band_low), float(band_high)],
            "entry_zone": f"{band_low:.4f}–{band_high:.4f}",
        }
    )


def compute_mss_signal(
    symbol: str,
    df: pd.DataFrame,
    rsi5: Optional[pd.Series] = None,
    rsi14: Optional[pd.Series] = None,
    macd_hist: Optional[pd.Series] = None,
    *,
    interval: str = "1min",
    # Time / bar guards
    allow_opening: bool = True,
    allow_midday: bool = True,
    allow_power: bool = True,
    allow_premarket: bool = False,
    allow_afterhours: bool = False,
    use_last_closed_only: bool = False,
    bar_closed_guard: bool = True,
    # VWAP config (for context + some POI ranking)
    vwap_logic: str = "session",
    session_vwap_include_premarket: bool = False,
    # Fib/vol knobs
    fib_lookback_bars: int = 240,
    orb_minutes: int = 15,
    liquidity_weighting: float = 0.55,
    target_atr_pct: float | None = None,
) -> SignalResult:
    """Strict MSS/ICT alert family.

    Philosophy:
      - Very selective: only fire when we can explicitly see
        raid -> displacement -> MSS break -> POI retest/accept.
      - Output is actionability-oriented (pullback band + trigger + monotonic targets).

    Returns SignalResult with bias in {MSS_LONG, MSS_SHORT, CHOP}.
    """

    if df is None or len(df) < 80:
        return SignalResult(symbol, "CHOP", 0, "Not enough data", None, None, None, None, None, None, None, {"family": "MSS"})

    # Use last closed bar if requested (prevents half-formed candle artifacts)
    dfx = df.copy()
    if use_last_closed_only and len(dfx) >= 2:
        dfx = dfx.iloc[:-1].copy()

    last_ts = dfx.index[-1]
    session = classify_session(last_ts)
    liquidity_phase = classify_liquidity_phase(last_ts)

    # Respect user time-of-day filters (same pattern as other engines).
    allow = {
        "OPENING": allow_opening,
        "MIDDAY": allow_midday,
        "POWER": allow_power,
        "PREMARKET": allow_premarket,
        "AFTERHOURS": allow_afterhours,
        "CLOSED": allow_afterhours,
    }.get(session, True)
    if not allow:
        return SignalResult(symbol, "CHOP", 0, f"Time filter blocks MSS ({session})", None, None, None, None, None, None, session, {"family": "MSS", "session": session})

    # --- Core series ---
    atr14 = calc_atr(dfx[["high", "low", "close"]], period=14)
    atr_last = float(atr14.iloc[-1]) if len(atr14) else 0.0

    # Vol normalization baseline (optional)
    atr_pct = float(atr_last / float(dfx["close"].iloc[-1])) if float(dfx["close"].iloc[-1]) else 0.0
    atr_score_scale = 1.0
    baseline_atr_pct = None
    if target_atr_pct is not None and isinstance(target_atr_pct, (float, int)) and target_atr_pct > 0:
        baseline_atr_pct = float(target_atr_pct)
        try:
            atr_score_scale = float(np.clip(baseline_atr_pct / max(atr_pct, 1e-9), 0.75, 1.25))
        except Exception:
            atr_score_scale = 1.0

    # --- Pivots: external (structure) + internal (MSS) ---
    ext_l = 6 if interval in ("1min", "5min") else 8
    ext_r = ext_l
    int_l = 2
    int_r = 2

    piv_low_ext = rolling_swing_lows(dfx["low"], left=ext_l, right=ext_r)
    piv_high_ext = rolling_swing_highs(dfx["high"], left=ext_l, right=ext_r)
    piv_low_int = rolling_swing_lows(dfx["low"], left=int_l, right=int_r)
    piv_high_int = rolling_swing_highs(dfx["high"], left=int_l, right=int_r)

    # --- Find most recent raid (liquidity sweep) ---
    raid_search = min(180, len(dfx) - 10)
    raid_i = None
    raid_side = None  # "bull" means swept lows
    raid_level = None

    # scan from near-end backwards for a clean sweep
    lows = dfx["low"].values
    highs = dfx["high"].values
    closes = dfx["close"].values

    for i in range(len(dfx) - 2, max(10, len(dfx) - raid_search), -1):
        # bullish raid: take external pivot low, wick below, close back above pivot (reclaim)
        pl, pl_i = _last_pivot_level(dfx, piv_low_ext, "low", before_idx=i)
        if pl is not None and pl_i is not None:
            if lows[i] < pl and closes[i] > pl:
                # require meaningful sweep size
                if atr_last > 0 and (pl - lows[i]) >= 0.15 * atr_last:
                    raid_i = i
                    raid_side = "bull"
                    raid_level = float(pl)
                    break
        # bearish raid: take external pivot high, wick above, close back below pivot
        ph, ph_i = _last_pivot_level(dfx, piv_high_ext, "high", before_idx=i)
        if ph is not None and ph_i is not None:
            if highs[i] > ph and closes[i] < ph:
                if atr_last > 0 and (highs[i] - ph) >= 0.15 * atr_last:
                    raid_i = i
                    raid_side = "bear"
                    raid_level = float(ph)
                    break

    if raid_i is None or raid_side is None:
        return SignalResult(symbol, "CHOP", 0, "No clean liquidity raid found", None, None, None, None, None, None, session, {"family": "MSS", "stage": "OFF", "liquidity_phase": liquidity_phase})

    # --- Displacement after raid ---
    tr = (dfx["high"] - dfx["low"]).rolling(20).median().fillna(method="bfill")
    disp_i = None
    disp_ratio = None

    for j in range(raid_i + 1, min(len(dfx), raid_i + 15)):
        rng = float(dfx["high"].iloc[j] - dfx["low"].iloc[j])
        med = float(tr.iloc[j]) if float(tr.iloc[j]) else 0.0
        if med <= 0:
            continue
        body = float(abs(dfx["close"].iloc[j] - dfx["open"].iloc[j]))
        dr = rng / med
        # directionality
        bull_dir = dfx["close"].iloc[j] > dfx["open"].iloc[j]
        bear_dir = dfx["close"].iloc[j] < dfx["open"].iloc[j]
        if raid_side == "bull" and bull_dir and dr >= 1.35 and (body / max(rng, 1e-9)) >= 0.55:
            disp_i = j
            disp_ratio = dr
            break
        if raid_side == "bear" and bear_dir and dr >= 1.35 and (body / max(rng, 1e-9)) >= 0.55:
            disp_i = j
            disp_ratio = dr
            break

    if disp_i is None:
        return SignalResult(symbol, "CHOP", 0, "Raid found but no displacement", None, None, None, None, None, None, session, {"family": "MSS", "stage": "OFF", "liquidity_phase": liquidity_phase, "raid_i": raid_i})

    # --- MSS break: break of internal pivot in displacement direction ---
    if raid_side == "bull":
        # internal pivot high between raid and displacement
        mss_level, mss_piv_i = _last_pivot_level(dfx, piv_high_int, "high", before_idx=disp_i)
        if mss_level is None:
            return SignalResult(symbol, "CHOP", 0, "No internal pivot for MSS", None, None, None, None, None, None, session, {"family": "MSS", "stage": "OFF"})
        mss_break_i = None
        for k in range(disp_i, min(len(dfx), disp_i + 20)):
            if float(dfx["close"].iloc[k]) > float(mss_level):
                mss_break_i = k
                break
        if mss_break_i is None:
            return SignalResult(symbol, "CHOP", 0, "No MSS break yet", None, None, None, None, None, None, session, {"family": "MSS", "stage": "OFF", "mss_level": float(mss_level)})
        bias = "MSS_LONG"
    else:
        mss_level, mss_piv_i = _last_pivot_level(dfx, piv_low_int, "low", before_idx=disp_i)
        if mss_level is None:
            return SignalResult(symbol, "CHOP", 0, "No internal pivot for MSS", None, None, None, None, None, None, session, {"family": "MSS", "stage": "OFF"})
        mss_break_i = None
        for k in range(disp_i, min(len(dfx), disp_i + 20)):
            if float(dfx["close"].iloc[k]) < float(mss_level):
                mss_break_i = k
                break
        if mss_break_i is None:
            return SignalResult(symbol, "CHOP", 0, "No MSS break yet", None, None, None, None, None, None, session, {"family": "MSS", "stage": "OFF", "mss_level": float(mss_level)})
        bias = "MSS_SHORT"

    # --- POI selection (order block / FVG / breaker) from raid->break window ---
    window_df = dfx.iloc[max(0, raid_i - 5): mss_break_i + 1].copy()

    poi_low = None
    poi_high = None
    poi_src = None

    # Order block
    try:
        ob = find_order_block(window_df, atr14.loc[window_df.index], side=("bull" if raid_side == "bull" else "bear"))
        if ob and isinstance(ob, dict):
            poi_low = float(ob.get("low"))
            poi_high = float(ob.get("high"))
            poi_src = "OB"
    except Exception:
        pass

    # FVG (prefer if present and tighter)
    try:
        fvg = detect_fvg(window_df)
        if fvg and isinstance(fvg, dict):
            fl = float(fvg.get("low"))
            fh = float(fvg.get("high"))
            if (poi_low is None) or (fh - fl) < (poi_high - poi_low):
                poi_low, poi_high, poi_src = fl, fh, "FVG"
    except Exception:
        pass

    # Breaker fallback
    if poi_low is None or poi_high is None:
        try:
            br = find_breaker_block(window_df, atr14.loc[window_df.index], side=("bull" if raid_side == "bull" else "bear"))
            if br and isinstance(br, dict):
                poi_low = float(br.get("low"))
                poi_high = float(br.get("high"))
                poi_src = "BREAKER"
        except Exception:
            pass

    if poi_low is None or poi_high is None:
        # last resort: midpoint of displacement candle
        poi_low = float(min(window_df["open"].iloc[-1], window_df["close"].iloc[-1]))
        poi_high = float(max(window_df["open"].iloc[-1], window_df["close"].iloc[-1]))
        poi_src = "DISP_BODY"

    poi_low, poi_high = float(min(poi_low, poi_high)), float(max(poi_low, poi_high))
    poi_mid = 0.5 * (poi_low + poi_high)

    # --- Retest + accept (CONFIRMED) ---
    touch_i = _first_touch_after(dfx, start_i=mss_break_i, zone_low=poi_low, zone_high=poi_high)
    retest_ok = touch_i is not None
    accept_ok = False
    if retest_ok:
        after = min(len(dfx) - 1, int(touch_i) + 3)
        if bias == "MSS_LONG":
            accept_ok = float(dfx["close"].iloc[after]) >= poi_mid
        else:
            accept_ok = float(dfx["close"].iloc[after]) <= poi_mid

    # --- Actionability: ATR-distance to POI band or trigger ---
    last_price = float(dfx["close"].iloc[-1])
    atr = max(atr_last, 1e-9)

    # trigger is the MSS break level (for long, above; for short, below)
    break_trigger = float(mss_level)
    dist_to_poi = 0.0
    if last_price < poi_low:
        dist_to_poi = (poi_low - last_price)
    elif last_price > poi_high:
        dist_to_poi = (last_price - poi_high)

    dist_to_trigger = abs(last_price - break_trigger)
    actionable_gate = (min(dist_to_poi, dist_to_trigger) <= 0.75 * atr)

    stage = None
    if actionable_gate:
        stage = "PRE"
        if retest_ok and accept_ok:
            stage = "CONFIRMED"

    # --- Entries / stops (strict + practical) ---
    pullback_entry = float(poi_mid)
    pb1 = float(poi_high)
    pb2 = float(poi_low)

    raid_extreme = float(dfx["low"].iloc[raid_i]) if bias == "MSS_LONG" else float(dfx["high"].iloc[raid_i])
    strict_stop = raid_extreme - 0.05 * atr if bias == "MSS_LONG" else raid_extreme + 0.05 * atr
    practical_stop = (poi_low - 0.10 * atr) if bias == "MSS_LONG" else (poi_high + 0.10 * atr)
    stop = float(practical_stop)

    # --- Targets (monotonic, structure-first) ---
    tp0 = None
    tp1 = None
    tp2 = None

    if bias == "MSS_LONG":
        # nearest internal pivot high above last
        candidates = []
        for i in np.where(piv_high_int.values)[0]:
            if i < len(dfx) and float(dfx["high"].iloc[i]) > last_price:
                candidates.append(float(dfx["high"].iloc[i]))
        candidates = sorted(set(candidates))
        tp0 = candidates[0] if candidates else float(last_price + 1.0 * atr)

        # next external pivot high (bigger pool)
        ext_cand = []
        for i in np.where(piv_high_ext.values)[0]:
            if i < len(dfx) and float(dfx["high"].iloc[i]) > float(tp0):
                ext_cand.append(float(dfx["high"].iloc[i]))
        ext_cand = sorted(set(ext_cand))
        tp1 = ext_cand[0] if ext_cand else float(tp0 + 1.0 * atr)

        # measured move from displacement
        disp_range = float(dfx["high"].iloc[disp_i] - dfx["low"].iloc[disp_i])
        tp2 = float(max(tp1, pullback_entry + max(disp_range, 1.2 * atr)))

    else:
        candidates = []
        for i in np.where(piv_low_int.values)[0]:
            if i < len(dfx) and float(dfx["low"].iloc[i]) < last_price:
                candidates.append(float(dfx["low"].iloc[i]))
        candidates = sorted(set(candidates), reverse=True)
        tp0 = candidates[0] if candidates else float(last_price - 1.0 * atr)

        ext_cand = []
        for i in np.where(piv_low_ext.values)[0]:
            if i < len(dfx) and float(dfx["low"].iloc[i]) < float(tp0):
                ext_cand.append(float(dfx["low"].iloc[i]))
        ext_cand = sorted(set(ext_cand), reverse=True)
        tp1 = ext_cand[0] if ext_cand else float(tp0 - 1.0 * atr)

        disp_range = float(dfx["high"].iloc[disp_i] - dfx["low"].iloc[disp_i])
        tp2 = float(min(tp1, pullback_entry - max(disp_range, 1.2 * atr)))

    # ensure monotonic ordering
    if bias == "MSS_LONG":
        tp0 = float(max(tp0, last_price))
        tp1 = float(max(tp1, tp0))
        tp2 = float(max(tp2, tp1))
    else:
        tp0 = float(min(tp0, last_price))
        tp1 = float(min(tp1, tp0))
        tp2 = float(min(tp2, tp1))

    # --- Score (quality-driven) ---
    score = 0.0
    why_bits = []

    # Raid quality (size)
    try:
        if raid_side == "bull":
            raid_size = float(raid_level - lows[raid_i])
        else:
            raid_size = float(highs[raid_i] - raid_level)
        raid_q = float(np.clip(raid_size / max(atr, 1e-9), 0.0, 2.0))
    except Exception:
        raid_q = 0.0

    score += 20.0 * min(1.0, raid_q)
    why_bits.append("Raid+reclaim")

    # Displacement quality
    dq = float(np.clip((disp_ratio or 0.0) / 2.0, 0.0, 1.0))
    score += 25.0 * dq
    why_bits.append("Displacement")

    # MSS break
    score += 20.0
    why_bits.append("MSS break")

    # POI quality
    if poi_src in ("FVG", "OB", "BREAKER"):
        score += 10.0
        why_bits.append(f"POI={poi_src}")

    # Retest/accept
    if retest_ok:
        score += 10.0
        why_bits.append("Retest")
    if accept_ok:
        score += 10.0
        why_bits.append("Accept")

    # RSI exhaustion guard (prevents buying top / selling bottom)
    if rsi5 is not None and rsi14 is not None:
        try:
            r5 = float(rsi5.iloc[-1])
            r14 = float(rsi14.iloc[-1])
            if bias == "MSS_LONG" and (r5 > 88 and r14 > 72):
                score -= 12.0
                why_bits.append("RSI exhausted")
            if bias == "MSS_SHORT" and (r5 < 12 and r14 < 28):
                score -= 12.0
                why_bits.append("RSI exhausted")
            else:
                score += 5.0
        except Exception:
            pass

    score *= float(atr_score_scale)
    score_i = _cap_score(score)

    actionable = stage in ("PRE", "CONFIRMED") and bias in ("MSS_LONG", "MSS_SHORT")

    reason = " ".join(why_bits)
    if stage is None:
        reason = reason + "; Too far from POI/trigger (ATR gating)"

    # ETA TP0 using same concept as other engines
    eta_min = None
    try:
        if atr_last > 0:
            dist = abs(float(tp0) - last_price)
            # rough minutes per ATR based on liquidity phase
            pace = 7.0 if liquidity_phase == "RTH" else 11.0
            eta_min = float(max(1.0, (dist / atr_last) * pace))
    except Exception:
        eta_min = None

    return SignalResult(
        symbol=symbol,
        # Keep the MSS family bias namespace intact so app-side routing/alerting
        # can key off (MSS_LONG/MSS_SHORT) without ambiguity.
        bias=bias if actionable else "CHOP",
        setup_score=score_i,
        reason=(f"MSS {stage or 'OFF'} — {reason}"),
        last_price=last_price,
        entry=pullback_entry if actionable else None,
        stop=stop if actionable else None,
        target_1r=float(tp0) if actionable else None,
        target_2r=float(tp1) if actionable else None,
        timestamp=last_ts,
        session=session,
        extras={
            "family": "MSS",
            "stage": stage,
            "actionable": actionable,
            "poi_src": poi_src,
            "pb1": pb1,
            "pb2": pb2,
            "pullback_entry": pullback_entry,
            "break_trigger": break_trigger,
            "strict_stop": float(strict_stop),
            "tp0": float(tp0),
            "tp1": float(tp1),
            "tp2": float(tp2),
            "eta_tp0_min": eta_min,
            "liquidity_phase": liquidity_phase,
            "raid_i": int(raid_i),
            "disp_i": int(disp_i),
            "mss_level": float(mss_level),
            "disp_ratio": float(disp_ratio) if disp_ratio is not None else None,
            "atr_pct": atr_pct,
            "baseline_atr_pct": baseline_atr_pct,
            "atr_score_scale": atr_score_scale,
            "vwap_logic": vwap_logic,
            "session_vwap_include_premarket": session_vwap_include_premarket,
        },
    )
