import html
import os
import re
import smtplib
import sys
import time
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==============================================================================
# 可調參數區（經驗初始值，實盤觀察後可依偏好微調）
# ==============================================================================
MIN_TURNOVER_TWD = 100_000_000       # 流動性門檻：日成交額 >= 1 億元
MIN_VOLUME_SHARES = 1_000_000        # 流動性門檻：或日成交量 >= 1,000 張（1,000,000 股）
MIN_TURNOVER_FLOOR_TWD = 50_000_000  # 千張條件之最低成交額底線 >= 5,000 萬元
MIN_CLOSE_POS = 0.65                 # 收盤需在當日 K 棒上緣 35% 內（防長上影線假突破）
MIN_COIL_DAYS = 40                   # 突破前近期橫盤壓縮觀察天數
MAX_COIL_RANGE_PCT = 0.35            # 近期橫盤振幅上限（35%，防 V 型急殺急彈）
PREBREAK_BAND_PCT = 0.04             # 創高前兆：距區間上緣 4% 內帶量測試

# 日線與週線突破週期分級（名稱, K棒數, 對應最小量比, 最大區間振幅上限）
DAILY_WINDOWS = [
    ("1年", 240, 1.8, 0.55),
    ("6個月", 120, 1.7, 0.45),
    ("3個月", 60, 1.5, 0.35),
]
WEEKLY_WINDOWS = [
    ("10年", 520, 2.0),
    ("5年", 260, 2.0),
    ("2年", 104, 1.8),
]

# 型態三（歷史高後盤整再突破）參數
REBREAK_MIN_BARS = 10            # 距離前一次歷史高點至少整理 10 個交易日
REBREAK_MAX_BARS = 90            # 最多 90 個交易日內重新突破
REBREAK_MAX_DD = 0.20            # 高檔換手期間最大回檔不超過 20%

# 新增提醒條件：盤整區間帶量突破(盤中 or 收盤)糾結均線 (5, 10, 20, 60MA)
# （注意：下方數值單位皆為百分比 %）
TANGLE_LOOKBACK_DAYS = 20        # 往回掃描均線糾結的天數（涵蓋甩轎前已緊密糾結的結構）
TANGLE_MIN_SPREAD_PCT = 5.5      # 期間內至少 1 天四線最大差距 <= 5.5%
TANGLE_LOOSE_SPREAD_PCT = 7.0    # 期間內至少 N 天四線差距 <= 7.0%
TANGLE_PERSIST_DAYS = 5          # 維持糾結的最低天數
TANGLE_BOX_DAYS = 60             # 盤整箱型檢視天數（不含今日）
TANGLE_MAX_BOX_RANGE_PCT = 38.0  # 60日最大振幅上限 %（容許小幅假跌破甩轎）
TANGLE_MIN_MA60_SLOPE_PCT = -3.0 # 60MA 近20日斜率下限 %（走平或上揚，排除空頭急跌）
TANGLE_MAX_DRAWDOWN_PCT = -28.0  # 近15日低點距60日高點最大回撤 %（排除跌深反彈）
TANGLE_MIN_VOL_RATIO = 1.5       # 相對前20日均量的最小量比
TANGLE_CLOSE_MIN_RET_PCT = 2.0   # 收盤突破最低漲幅 %
TANGLE_HIGH_MIN_RET_PCT = 1.5    # 盤中突破（未站穩）最低漲幅 %

MAIN_BREAKOUT_CATEGORIES = {
    "型態三_第二段滾水區",
    "型態二_歷史新高",
    "型態一_區間新高",
}

# 批次抓取設定（控制請求速度，降低限流機率）
CHUNK_SIZE = 80
CHUNK_SLEEP_SEC = 1.5
HISTORY_PERIOD = "max"           # 抓取最長還原歷史以計算 10Y / 歷史新高
REQUEST_TIMEOUT = 20

# 證交所常見產業代碼對照表（若官方異動或已為文字名稱則原樣保留）
INDUSTRY_MAP = {
    "01": "水泥工業", "02": "食品工業", "03": "塑膠工業", "04": "紡織纖維",
    "05": "電機機械", "06": "電器電纜", "08": "玻璃陶瓷", "09": "造紙工業",
    "10": "鋼鐵工業", "11": "橡膠工業", "12": "汽車工業", "14": "建材營造",
    "15": "航運業", "16": "觀光餐旅", "17": "金融保險業", "18": "貿易百貨",
    "20": "其他業", "21": "化學工業", "22": "生技醫療業", "23": "油電燃氣業",
    "24": "半導體業", "25": "電腦及週邊設備業", "26": "光電業", "27": "通信網路業",
    "28": "電子零組件業", "29": "電子通路業", "30": "資訊服務業", "31": "其他電子業",
    "32": "文化創意業", "33": "農業科技業", "34": "電子商務", "35": "綠能環保",
    "36": "數位雲端", "37": "運動休閒", "38": "居家生活",
}

DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
UNIVERSE_CACHE = DATA_DIR / "universe.csv"


# ==============================================================================
# 1. 取得上市櫃普通股清單與產業分類
# ==============================================================================
EXCLUDED_INDUSTRIES = {
    "ETF", "ETN", "受益證券", "存託憑證", "指數投資證券",
    "大盤", "Index", "所有證券", "權證",
}


def _map_industry(raw_val: str) -> str:
    val = str(raw_val or "").strip()
    if not val:
        return "未分類"
    padded = val.zfill(2) if val.isdigit() else val
    return INDUSTRY_MAP.get(padded, val)


def _fetch_finmind_list() -> list[dict]:
    """透過 FinMind 公開資料集一次取得上市＋上櫃清單（對海外雲端伺服器穩定）。"""
    resp = requests.get(
        "https://api.finmindtrade.com/api/v4/data",
        params={"dataset": "TaiwanStockInfo"},
        timeout=30,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    resp.raise_for_status()
    payload = resp.json()
    rows = payload.get("data", [])
    if not rows:
        raise ValueError(f"FinMind 回傳空資料：{payload.get('msg')}")

    df_raw = pd.DataFrame(rows)
    df_raw = df_raw[df_raw["type"].isin(["twse", "tpex"])].copy()

    # 若曾經轉上市/上櫃留下重複列，優先保留最新日期與上市(twse)紀錄
    df_raw["_priority"] = np.where(df_raw["type"] == "twse", 1, 0)
    if "date" in df_raw.columns:
        df_raw["date"] = df_raw["date"].fillna("").astype(str)
        sort_cols = ["date", "_priority"]
    else:
        sort_cols = ["_priority"]
    df_raw = df_raw.sort_values(sort_cols, ascending=False).drop_duplicates(subset=["stock_id"])

    items = []
    for _, r in df_raw.iterrows():
        code = str(r.get("stock_id") or "").strip()
        if not re.fullmatch(r"\d{4}", code):
            continue
        if code.startswith("00") or code.startswith("91"):  # 排除 ETF 與 TDR
            continue
        ind = str(r.get("industry_category") or "未分類").strip()
        if ind in EXCLUDED_INDUSTRIES:
            continue
        name = str(r.get("stock_name") or code).strip()
        is_twse = r.get("type") == "twse"
        items.append({
            "ticker": f"{code}{'.TW' if is_twse else '.TWO'}",
            "code": code,
            "name": name,
            "market": "上市" if is_twse else "上櫃",
            "industry": ind,
        })
    return items


def _fetch_openapi_list(url: str, suffix: str, market_label: str) -> list[dict]:
    resp = requests.get(url, timeout=REQUEST_TIMEOUT, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    rows = resp.json()
    items = []
    for r in rows:
        code = str(r.get("公司代號") or r.get("SecuritiesCompanyCode") or "").strip()
        if not re.fullmatch(r"\d{4}", code):
            continue
        if code.startswith("00") or code.startswith("91"):
            continue
        name = str(r.get("公司簡稱") or r.get("CompanyAbbreviation") or r.get("公司名稱") or code).strip()
        ind = _map_industry(r.get("產業別") or r.get("IndustryCategory") or "")
        items.append({
            "ticker": f"{code}{suffix}",
            "code": code,
            "name": name,
            "market": market_label,
            "industry": ind,
        })
    return items


def load_universe() -> pd.DataFrame:
    """優先使用 FinMind（海外 IP 穩定），失敗才備援改抓證交所/櫃買與本地 CSV。"""
    # 1. 優先：FinMind TaiwanStockInfo
    try:
        records = _fetch_finmind_list()
        if len(records) >= 1200:
            df_u = pd.DataFrame(records).drop_duplicates(subset=["code"]).reset_index(drop=True)
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            df_u.to_csv(OUTPUT_DIR / "universe_latest.csv", index=False, encoding="utf-8-sig")
            print(f"[Universe] FinMind 抓取成功：共 {len(df_u)} 檔上市櫃普通股")
            return df_u
    except Exception as e:
        print(f"[Universe] FinMind 抓取失敗（改試 OpenAPI）：{e}")

    # 2. 備援：證交所與櫃買分開抓取（單邊逾時不影響另一邊）
    records = []
    for url, suffix, label in [
        ("https://openapi.twse.com.tw/v1/opendata/t187ap03_L", ".TW", "上市"),
        ("https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O", ".TWO", "上櫃"),
    ]:
        try:
            part = _fetch_openapi_list(url, suffix, label)
            records.extend(part)
            print(f"[Universe] OpenAPI {label} 抓取成功：{len(part)} 檔")
        except Exception as e:
            print(f"[Universe] OpenAPI {label} 抓取失敗：{e}")

    if len(records) >= 800:
        df_u = pd.DataFrame(records).drop_duplicates(subset=["code"]).reset_index(drop=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        df_u.to_csv(OUTPUT_DIR / "universe_latest.csv", index=False, encoding="utf-8-sig")
        return df_u

    # 3. 最後備援：本地快取 data/universe.csv
    if UNIVERSE_CACHE.exists():
        df_u = pd.read_csv(UNIVERSE_CACHE, dtype={"code": str})
        df_u["code"] = df_u["code"].str.zfill(4)
        if "ticker" not in df_u.columns:
            df_u["ticker"] = df_u["code"] + np.where(df_u["market"] == "上櫃", ".TWO", ".TW")
        print(f"[Universe] 使用本地備援清單 {UNIVERSE_CACHE}：{len(df_u)} 檔")
        return df_u

    raise RuntimeError(
        "無法取得台股清單：FinMind 與 OpenAPI 均連線失敗且找不到 data/universe.csv。"
    )


# ==============================================================================
# 2. 休市日偵測與大盤基準數據
# ==============================================================================
def check_market_open(today_tw) -> tuple[bool, dict]:
    """用 ^TWII 與 2330.TW 確認今日是否開市及大盤強弱基準。"""
    bench = yf.download("^TWII", period="6mo", auto_adjust=True, progress=False)
    tsm = yf.download("2330.TW", period="1mo", auto_adjust=True, progress=False)

    # 相容 yfinance 單一標的可能回傳 MultiIndex 的情況
    if isinstance(bench.columns, pd.MultiIndex):
        bench.columns = bench.columns.get_level_values(0)
    if isinstance(tsm.columns, pd.MultiIndex):
        tsm.columns = tsm.columns.get_level_values(0)

    bench = bench.dropna(subset=["Close"])
    if bench.empty:
        return False, {}

    last_twii_date = pd.to_datetime(bench.index[-1]).date()
    last_tsm_date = pd.to_datetime(tsm.index[-1]).date() if not tsm.empty else None
    market_date = max(d for d in [last_twii_date, last_tsm_date] if d is not None)

    is_today_open = (market_date == today_tw)

    close_s = bench["Close"]
    last_c = float(close_s.iloc[-1])
    prev_c = float(close_s.iloc[-2]) if len(close_s) >= 2 else last_c
    ret_1d = (last_c / prev_c - 1) * 100
    ret_20d = (last_c / float(close_s.iloc[-21]) - 1) * 100 if len(close_s) >= 21 else 0.0
    ret_60d = (last_c / float(close_s.iloc[-61]) - 1) * 100 if len(close_s) >= 61 else 0.0
    ma20 = float(close_s.rolling(20).mean().iloc[-1])
    ma60 = float(close_s.rolling(60).mean().iloc[-1]) if len(close_s) >= 60 else ma20

    # 季調整／結算敏感日提示（3/6/9/12 月第 3 個週五）
    is_rebalance_day = (
        today_tw.month in (3, 6, 9, 12)
        and today_tw.weekday() == 4
        and 15 <= today_tw.day <= 21
    )

    info = {
        "market_date": market_date.strftime("%Y-%m-%d"),
        "twii_close": round(last_c, 2),
        "twii_chg_pct": round(ret_1d, 2),
        "twii_ret_20d": round(ret_20d, 2),
        "twii_ret_60d": round(ret_60d, 2),
        "twii_ma20": round(ma20, 2),
        "twii_ma60": round(ma60, 2),
        "above_ma20": last_c >= ma20,
        "above_ma60": last_c >= ma60,
        "is_rebalance_day": is_rebalance_day,
    }
    return is_today_open, info


# ==============================================================================
# 3. 單檔個股右側型態判定引擎
# ==============================================================================
def analyze_stock(df: pd.DataFrame, meta: dict, market_date_str: str, bench: dict) -> dict | None:
    if len(df) < 85:
        return None

    last_date_str = pd.to_datetime(df.index[-1]).strftime("%Y-%m-%d")
    if last_date_str != market_date_str:
        return None  # 停牌、下市或資料尚未更新

    close_s = df["Close"]
    close = float(close_s.iloc[-1])
    high = float(df["High"].iloc[-1])
    low = float(df["Low"].iloc[-1])
    vol = float(df["Volume"].iloc[-1])

    past = df.iloc[:-1]
    prev_close = float(past["Close"].iloc[-1])
    turnover_twd = close * vol

    # --- A. 流動性濾網（方案 B：日成交額 >= 1 億，或 >= 1,000 張且成交額 >= 5,000 萬）---
    if not (
        turnover_twd >= MIN_TURNOVER_TWD
        or (vol >= MIN_VOLUME_SHARES and turnover_twd >= MIN_TURNOVER_FLOOR_TWD)
    ):
        return None

    # --- B. 基本指標與 K 棒強度 ---
    daily_ret_pct = (close / prev_close - 1) * 100
    is_limit_up_lock = (daily_ret_pct >= 9.4) and (abs(high - low) / max(close, 1e-6) < 0.002)
    day_range = high - low
    close_pos = 1.0 if day_range <= 0 else (close - low) / day_range
    if close_pos < MIN_CLOSE_POS:
        return None

    vol_ma20 = float(past["Volume"].tail(20).mean())
    vol_ratio = vol / vol_ma20 if vol_ma20 > 0 else 0.0

    # --- C. 嚴格防跌深反彈均線濾網 ---
    ma20_s = close_s.rolling(20).mean()
    ma60_s = close_s.rolling(60).mean()
    ma20 = float(ma20_s.iloc[-1])
    ma60 = float(ma60_s.iloc[-1])
    ma60_prev = float(ma60_s.iloc[-11])  # 兩週前季線

    # 必須站上月線與季線，且季線走平或翻揚（不接受空頭排列急彈）
    if not (close > ma20 and close > ma60 and ma20 >= ma60 * 0.98 and ma60 >= ma60_prev):
        return None

    # 相對強度 RS（超越大盤 20D / 60D 報酬差值，百分點）
    rs_20d = (close / float(close_s.iloc[-21]) - 1) * 100 - bench["twii_ret_20d"]
    rs_60d = (close / float(close_s.iloc[-61]) - 1) * 100 - bench["twii_ret_60d"]

    # 突破前近期橫盤壓縮幅度（嚴格辨識是否有盤整）
    coil_df = past.tail(MIN_COIL_DAYS)
    coil_low = float(coil_df["Low"].min())
    coil_high = float(coil_df["High"].max())
    coil_range_pct = (coil_high - coil_low) / coil_low if coil_low > 0 else 99.0

    vol_ok = lambda min_mult: (vol_ratio >= min_mult) or (is_limit_up_lock and vol_ratio >= 0.8)

    category = None
    breakout_label = ""
    box_range_display = round(coil_range_pct * 100, 1)

    # --- D. 型態三：歷史高後盤整再突破（第二段滾水區）---
    if len(past) >= 240:
        high_arr = past["High"].to_numpy()
        ath_pos = int(np.argmax(high_arr))
        prior_ath = float(high_arr[ath_pos])
        bars_since_ath = len(past) - 1 - ath_pos

        if REBREAK_MIN_BARS <= bars_since_ath <= REBREAK_MAX_BARS:
            pullback_low = float(past["Low"].iloc[ath_pos:].min())
            max_dd = (prior_ath - pullback_low) / prior_ath
            if max_dd <= REBREAK_MAX_DD and close > prior_ath and prev_close <= prior_ath and vol_ok(1.3):
                category = "型態三_第二段滾水區"
                breakout_label = f"高檔換手{bars_since_ath}日再創高(回檔{max_dd*100:.1f}%)"

    # --- E. 型態二：歷史新高（ATH，至少滿 1 年交易資料）---
    if category is None and len(past) >= 240:
        prior_ath = float(past["High"].max())
        if close > prior_ath and vol_ok(1.2):
            prior_ath_before_prev = float(past["High"].iloc[:-1].max())
            day_tag = "首日突破" if prev_close <= prior_ath_before_prev else "續創新高"
            category = "型態二_歷史新高"
            breakout_label = f"歷史新高({day_tag})"

    # --- F. 型態一：橫盤區間新高（週 K 大週期 → 日 K 週期分級）---
    if category is None and coil_range_pct <= MAX_COIL_RANGE_PCT:
        # 1) 週 K 大週期（2年 / 5年 / 10年）
        df_w = df.resample("W-FRI").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        ).dropna()
        # 嚴格排除當週未完成 K 棒（避免未來函數）
        past_w = df_w.iloc[:-1] if len(df_w) >= 2 else df_w

        for label, w_bars, min_mult in WEEKLY_WINDOWS:
            if len(past_w) < w_bars:
                continue
            w_high = float(past_w["High"].tail(w_bars).max())
            if close > w_high and prev_close <= w_high and vol_ok(min_mult):
                category = "型態一_區間新高"
                breakout_label = f"{label}週K突破"
                break

        # 2) 日 K 週期（1年 / 6個月 / 3個月）
        if category is None:
            for label, d_bars, min_mult, max_box in DAILY_WINDOWS:
                if len(past) < d_bars:
                    continue
                win = past.tail(d_bars)
                d_high = float(win["High"].max())
                d_low = float(win["Low"].min())
                win_range_pct = (d_high - d_low) / d_low if d_low > 0 else 99.0
                if (
                    win_range_pct <= max_box
                    and close > d_high
                    and prev_close <= d_high
                    and vol_ok(min_mult)
                ):
                    category = "型態一_區間新高"
                    breakout_label = f"{label}日K突破"
                    box_range_display = round(win_range_pct * 100, 1)
                    break

    # --- G. 創高前兆：橫盤區間內帶量測試上緣 ---
    if category is None and coil_range_pct <= 0.25 and vol_ratio >= 1.5:
        if len(past) >= 60:
            box_60_high = float(past["High"].tail(60).max())
            if box_60_high * (1 - PREBREAK_BAND_PCT) <= close <= box_60_high:
                category = "前兆_帶量測試上緣"
                breakout_label = "距3個月高點<4%帶量測試"

    if category is None:
        return None

    return {
        "category": category,
        "code": meta["code"],
        "name": meta["name"],
        "market": meta["market"],
        "industry": meta["industry"],
        "close": round(close, 2),
        "ret_pct": round(daily_ret_pct, 2),
        "turnover_亿": round(turnover_twd / 1e8, 2),
        "vol_lots": int(round(vol / 1000)),
        "vol_ratio": round(vol_ratio, 2),
        "coil_pct": box_range_display,
        "rs_20d": round(rs_20d, 1),
        "rs_60d": round(rs_60d, 1),
        "signal": breakout_label,
        "limit_up_lock": is_limit_up_lock,
    }


def analyze_tangle_breakout(df: pd.DataFrame, meta: dict, market_date_str: str, bench: dict) -> dict | None:
    """
    獨立條件提醒：盤整區間內，帶量突破(盤中 or 收盤)糾結均線 (5, 10, 20, 60MA)。
    刻意獨立於 analyze_stock 的 close_pos / 嚴格多頭均線濾網之外，
    以涵蓋「糾結後小幅甩轎、今日剛穿線起漲（如 2379）」或「盤中突破未站穩」的提早訊號。
    """
    if len(df) < 85:
        return None

    last_date_str = pd.to_datetime(df.index[-1]).strftime("%Y-%m-%d")
    if last_date_str != market_date_str:
        return None

    close_s = df["Close"].astype(float)
    high_s = df["High"].astype(float)
    low_s = df["Low"].astype(float)
    open_s = df["Open"].astype(float)
    vol_s = df["Volume"].astype(float)

    past = df.iloc[:-1]
    close = float(close_s.iloc[-1])
    high = float(high_s.iloc[-1])
    low = float(low_s.iloc[-1])
    open_ = float(open_s.iloc[-1])
    vol = float(vol_s.iloc[-1])
    prev_close = float(past["Close"].iloc[-1])
    if prev_close <= 0:
        return None

    # --- A. 流動性濾網（與主策略一致：日成交額 >= 1 億，或 >= 1,000 張且成交額 >= 5,000 萬）---
    turnover_twd = close * vol
    if not (
        turnover_twd >= MIN_TURNOVER_TWD
        or (vol >= MIN_VOLUME_SHARES and turnover_twd >= MIN_TURNOVER_FLOOR_TWD)
    ):
        return None

    # --- B. 量能與漲幅計算 ---
    daily_ret_pct = (close / prev_close - 1) * 100
    is_limit_up_lock = (daily_ret_pct >= 9.4) and (abs(high - low) / max(close, 1e-6) < 0.002)
    vol_ma20 = float(past["Volume"].astype(float).tail(20).mean())
    if vol_ma20 <= 0:
        return None
    vol_ratio = vol / vol_ma20
    if not ((vol_ratio >= TANGLE_MIN_VOL_RATIO) or (is_limit_up_lock and vol_ratio >= 0.8)):
        return None

    # --- C. 均線糾結檢查（回溯 t-20 ~ t-1，避開甩轎當下暫時拉開 5MA）---
    ma5 = close_s.rolling(5).mean()
    ma10 = close_s.rolling(10).mean()
    ma20 = close_s.rolling(20).mean()
    ma60 = close_s.rolling(60).mean()
    ma120 = close_s.rolling(120).mean()
    ma240 = close_s.rolling(240).mean()

    if pd.isna(ma60.iloc[-1]) or pd.isna(ma60.iloc[-21]) or float(ma60.iloc[-21]) <= 0:
        return None

    ma_df = pd.concat([ma5, ma10, ma20, ma60], axis=1)
    ma_max = ma_df.max(axis=1)
    ma_min = ma_df.min(axis=1)
    spread_pct = (ma_max - ma_min) / ma_min.replace(0, np.nan) * 100.0

    hist_spread = spread_pct.iloc[-(TANGLE_LOOKBACK_DAYS + 1):-1].dropna()
    if len(hist_spread) < TANGLE_LOOKBACK_DAYS - 2:
        return None

    min_spread = float(hist_spread.min())
    tangle_days = int((hist_spread <= TANGLE_LOOSE_SPREAD_PCT).sum())
    if min_spread > TANGLE_MIN_SPREAD_PCT or tangle_days < TANGLE_PERSIST_DAYS:
        return None

    # --- D. 盤整箱型＋排除急跌空頭反彈 ---
    box_df = past.tail(TANGLE_BOX_DAYS)
    box_high = float(box_df["High"].astype(float).max())
    box_low = float(box_df["Low"].astype(float).min())
    if box_low <= 0 or box_high <= 0:
        return None
    box_range_pct = (box_high - box_low) / box_low * 100.0
    if box_range_pct > TANGLE_MAX_BOX_RANGE_PCT:
        return None

    ma60_slope_pct = float((ma60.iloc[-1] / ma60.iloc[-21] - 1.0) * 100.0)
    if ma60_slope_pct < TANGLE_MIN_MA60_SLOPE_PCT:
        return None

    recent_low_15 = float(past["Low"].astype(float).tail(15).min())
    drawdown_pct = (recent_low_15 / box_high - 1.0) * 100.0
    if drawdown_pct < TANGLE_MAX_DRAWDOWN_PCT:
        return None

    # --- E. 首日突破觸發（盤中 or 收盤）---
    prev_ma_max = float(ma_max.iloc[-2])
    ma_max_now = float(ma_max.iloc[-1])
    if pd.isna(prev_ma_max) or pd.isna(ma_max_now) or prev_close > prev_ma_max * 1.005:
        return None

    is_close_break = (
        close > ma_max_now
        and daily_ret_pct >= TANGLE_CLOSE_MIN_RET_PCT
        and close >= open_ * 0.995  # 排除明顯開高走低長黑 K
    )
    is_intraday_break = (
        high > ma_max_now
        and close <= ma_max_now
        and daily_ret_pct >= TANGLE_HIGH_MIN_RET_PCT
    )
    if not (is_close_break or is_intraday_break):
        return None

    # --- F. 相對強度與長天期均線位階標記 ---
    rs_20d = (close / float(close_s.iloc[-21]) - 1) * 100 - bench["twii_ret_20d"]
    rs_60d = (close / float(close_s.iloc[-61]) - 1) * 100 - bench["twii_ret_60d"]

    notes = []
    if pd.notna(ma240.iloc[-1]):
        notes.append("年線上" if close >= float(ma240.iloc[-1]) else "⚠️年線下")
    if pd.notna(ma120.iloc[-1]) and close < float(ma120.iloc[-1]):
        notes.append("⚠️半年線反壓")
    note_str = "｜" + "/".join(notes) if notes else ""

    break_type = "收盤突破" if is_close_break else "盤中突破(未站穩)"
    category = (
        "提醒_糾結均線突破(收盤)" if is_close_break else "提醒_糾結均線突破(盤中)"
    )

    return {
        "category": category,
        "code": meta["code"],
        "name": meta["name"],
        "market": meta["market"],
        "industry": meta["industry"],
        "close": round(close, 2),
        "ret_pct": round(daily_ret_pct, 2),
        "turnover_亿": round(turnover_twd / 1e8, 2),
        "vol_lots": int(round(vol / 1000)),
        "vol_ratio": round(vol_ratio, 2),
        "coil_pct": round(box_range_pct, 1),
        "rs_20d": round(rs_20d, 1),
        "rs_60d": round(rs_60d, 1),
        "signal": (
            f"{break_type}4線({ma_max_now:.1f})"
            f"｜20D最緊{min_spread:.1f}%({tangle_days}日)"
            f"｜60MA{ma60_slope_pct:+.1f}%{note_str}"
        ),
        "limit_up_lock": is_limit_up_lock,
    }


# ==============================================================================
# 4. 批次下載全市場與執行篩選
# ==============================================================================
def run_screening(universe: pd.DataFrame, bench: dict) -> pd.DataFrame:
    tickers = universe["ticker"].tolist()
    meta_map = universe.set_index("ticker").to_dict(orient="index")
    market_date_str = bench["market_date"]
    results = []

    total_chunks = (len(tickers) + CHUNK_SIZE - 1) // CHUNK_SIZE
    for i in range(0, len(tickers), CHUNK_SIZE):
        chunk = tickers[i : i + CHUNK_SIZE]
        chunk_idx = i // CHUNK_SIZE + 1
        print(f"[Download] 批次 {chunk_idx}/{total_chunks} ({len(chunk)} 檔)...")

        raw = None
        for attempt in range(2):
            try:
                raw = yf.download(
                    chunk,
                    period=HISTORY_PERIOD,
                    auto_adjust=True,
                    group_by="ticker",
                    threads=True,
                    progress=False,
                )
                break
            except Exception as e:
                print(f"  第 {attempt+1} 次下載失敗：{e}")
                time.sleep(3)

        if raw is None or raw.empty:
            continue

        for t in chunk:
            try:
                if len(chunk) == 1:
                    sub = raw.copy()
                elif isinstance(raw.columns, pd.MultiIndex):
                    if t not in raw.columns.get_level_values(0):
                        continue
                    sub = raw[t].copy()
                else:
                    continue

                sub = sub.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
                sub = sub[sub["Volume"] > 0]
                if len(sub) < 85:
                    continue

                res = analyze_stock(sub, meta_map[t], market_date_str, bench)
                if res:
                    results.append(res)

                tangle_res = analyze_tangle_breakout(sub, meta_map[t], market_date_str, bench)
                if tangle_res:
                    results.append(tangle_res)
            except Exception:
                continue

        time.sleep(CHUNK_SLEEP_SEC)

    if not results:
        return pd.DataFrame()

    df_res = pd.DataFrame(results)
    df_res = df_res.sort_values(
        by=["category", "rs_20d", "vol_ratio"], ascending=[True, False, False]
    ).reset_index(drop=True)
    return df_res


# ==============================================================================
# 5. 報表產生（HTML Email + 純文字 Gemini 貼上區）
# ==============================================================================
def build_reports(df: pd.DataFrame, bench: dict) -> tuple[str, str, str]:
    d = bench["market_date"]

    if not df.empty:
        tangle_mask = df["category"].str.startswith("提醒_糾結均線突破")
        main_cnt = int((~tangle_mask).sum())
        tangle_cnt = int(tangle_mask.sum())
    else:
        main_cnt = 0
        tangle_cnt = 0

    subject = f"台股右側滾水區初篩 {d}｜命中 {main_cnt} 檔"
    if tangle_cnt > 0:
        subject += f"｜糾結突破提醒 {tangle_cnt} 檔"

    rebalance_warn = ""
    if bench["is_rebalance_day"]:
        rebalance_warn = "⚠️ 今日適逢季月第三個週五（留意富時/指數調整與期權結算之尾盤被動量雜訊）"

    ma_status = (
        f"月線 {'站上' if bench['above_ma20'] else '跌破'}（{bench['twii_ma20']}）｜"
        f"季線 {'站上' if bench['above_ma60'] else '跌破'}（{bench['twii_ma60']}）"
    )

    # 族群共振統計（僅計算已突破三類，不含前兆與糾結提醒，避免重複計數）
    sector_lines = []
    sector_html_rows = ""
    if not df.empty:
        brk = df[df["category"].isin(MAIN_BREAKOUT_CATEGORIES)]
        if not brk.empty:
            grp = (
                brk.groupby("industry")
                .agg(count=("code", "count"), stocks=("name", lambda s: "、".join(s)))
                .sort_values("count", ascending=False)
                .reset_index()
            )
            for _, row in grp.iterrows():
                tag = "🔥 族群共振候選" if row["count"] >= 2 else "個股單飛"
                sector_lines.append(f"- {row['industry']}（{row['count']} 檔，{tag}）：{row['stocks']}")
                sector_html_rows += (
                    f"<tr><td>{html.escape(row['industry'])}</td>"
                    f"<td align='center'><b>{row['count']}</b></td>"
                    f"<td>{tag}</td>"
                    f"<td>{html.escape(row['stocks'])}</td></tr>"
                )

    sections = [
        ("型態三_第二段滾水區", "型態三：歷史高後盤整再突破（第二段獲利滾水區）"),
        ("型態二_歷史新高", "型態二：歷史新高（ATH）"),
        ("型態一_區間新高", "型態一：日/週 K 橫盤區間新高（含週期分級）"),
        ("前兆_帶量測試上緣", "創高前兆：橫盤區間內帶量測試上緣"),
        ("提醒_糾結均線突破(收盤)", "條件提醒：盤整帶量突破糾結均線（5/10/20/60MA・收盤站上）"),
        ("提醒_糾結均線突破(盤中)", "條件提醒：盤整帶量突破糾結均線（5/10/20/60MA・盤中突破未站穩）"),
    ]

    html_sections = ""
    gemini_paste_lines = [
        f"以下是 {d} Python 全市場初篩（已過濾流動性與跌深反彈，含糾結均線突破提醒）名單，請幫我做：1. 往外畫圈族群共振分析（同產業→同集團→大題材）、2. 三大法人籌碼與融資檢核、3. 營收催化劑與被動換倉雜訊排雷。",
        f"大盤：加權收 {bench['twii_close']} ({bench['twii_chg_pct']:+.2f}%)，{ma_status}",
    ]
    if rebalance_warn:
        gemini_paste_lines.append(rebalance_warn)

    for key, title in sections:
        sub = df[df["category"] == key] if not df.empty else pd.DataFrame()
        border_color = "#dd6b20" if key.startswith("提醒_") else "#2b6cb0"
        thead_bg = "#fffaf0" if key.startswith("提醒_") else "#f0f4f8"

        if sub.empty:
            html_sections += f"<h3>{title}</h3><p style='color:#666;'>今日無符合條件標的。</p>"
            continue

        rows_html = ""
        gemini_paste_lines.append(f"\n【{title}】({len(sub)} 檔)")
        for _, r in sub.iterrows():
            lock_badge = " 🔒鎖" if r["limit_up_lock"] else ""
            rows_html += (
                f"<tr>"
                f"<td><b>{r['code']} {html.escape(r['name'])}</b>{lock_badge}</td>"
                f"<td>{html.escape(r['industry'])}</td>"
                f"<td align='right'>{r['close']}</td>"
                f"<td align='right'>{r['ret_pct']:+.2f}%</td>"
                f"<td align='right'>{r['turnover_亿']} 億</td>"
                f"<td align='right'>{r['vol_ratio']}x</td>"
                f"<td align='right'>{r['coil_pct']}%</td>"
                f"<td align='right'>{r['rs_20d']:+.1f}</td>"
                f"<td>{html.escape(r['signal'])}</td>"
                f"</tr>"
            )
            gemini_paste_lines.append(
                f"{r['code']} {r['name']}｜{r['industry']}｜收 {r['close']} ({r['ret_pct']:+.2f}%)｜量比 {r['vol_ratio']}x｜成交額 {r['turnover_亿']}億｜{r['signal']}"
            )

        html_sections += f"""
        <h3 style="margin-top:20px;border-bottom:2px solid {border_color};padding-bottom:4px;">{title}（{len(sub)} 檔）</h3>
        <table border="1" cellpadding="6" cellspacing="0" style="border-collapse:collapse;width:100%;font-size:13px;border-color:#ddd;">
          <thead style="background:{thead_bg};">
            <tr>
              <th>代號/名稱</th><th>產業</th><th>收盤</th><th>漲跌</th>
              <th>成交額</th><th>量比(20D)</th><th>盤整振幅</th><th>RS(20D)</th><th>訊號</th>
            </tr>
          </thead>
          <tbody>{rows_html}</tbody>
        </table>
        """

    gemini_text = "\n".join(gemini_paste_lines)
    warn_html = f"<p style='color:#c53030;font-weight:bold;'>{rebalance_warn}</p>" if rebalance_warn else ""
    sector_html = (
        f"""
        <h3 style="margin-top:20px;border-bottom:2px solid #d69e2e;padding-bottom:4px;">族群共振初篩（依證交所/櫃買產業分類）</h3>
        <table border="1" cellpadding="6" cellspacing="0" style="border-collapse:collapse;width:100%;font-size:13px;border-color:#ddd;">
          <thead style="background:#fefcbf;">
            <tr><th>產業別</th><th>家數</th><th>判定</th><th>命中標的</th></tr>
          </thead>
          <tbody>{sector_html_rows}</tbody>
        </table>
        """
        if sector_html_rows
        else "<p style='color:#666;'>今日無已突破標的可供族群歸納。</p>"
    )

    html_body = f"""
    <div style="font-family:-apple-system,BlinkMacSystemFont,'Noto Sans TC',sans-serif;color:#1a202c;max-width:860px;">
      <h2 style="margin-bottom:6px;">台股右側滾水區初篩報表（{d}）</h2>
      <p style="margin:4px 0;">
        <b>加權指數：</b>{bench['twii_close']}（{bench['twii_chg_pct']:+.2f}%）｜{ma_status}
      </p>
      {warn_html}
      {sector_html}
      {html_sections}
      <h3 style="margin-top:24px;">📋 直接複製貼給 Gemini 深度解讀</h3>
      <pre style="background:#f7fafc;border:1px solid #e2e8f0;padding:12px;font-size:12px;white-space:pre-wrap;">{html.escape(gemini_text)}</pre>
      <p style="color:#718096;font-size:11px;margin-top:16px;">
        資料源：yfinance 還原權息日 K；已套用流動性（日成交額≥1億，或量≥1,000張且成交額≥5,000萬）。主策略嚴格要求站上月/季線且季線未下彎；糾結均線突破提醒採 5/10/20/60MA 往回 20 日收斂偵測（含盤中/收盤突破與半年線/年線位階標記）。
      </p>
    </div>
    """

    return subject, gemini_text, html_body


# ==============================================================================
# 6. 寄送 Gmail / Telegram 推播
# ==============================================================================
def send_gmail(subject: str, text_body: str, html_body: str) -> None:
    user = os.environ.get("GMAIL_USER")
    app_pw = os.environ.get("GMAIL_APP_PASSWORD")
    recipient = os.environ.get("RECIPIENT_EMAIL") or user
    if not (user and app_pw and recipient):
        print("[Gmail] 未設定環境變數，跳過寄信。")
        return

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = recipient
    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(user, app_pw)
        server.sendmail(user, [recipient], msg.as_string())
    print(f"[Gmail] 已寄出至 {recipient}")


def send_telegram(text: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not (token and chat_id):
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    max_len = 3800
    for i in range(0, len(text), max_len):
        chunk = text[i : i + max_len]
        requests.post(url, json={"chat_id": chat_id, "text": chunk}, timeout=15)
    print("[Telegram] 推播完成")


def main() -> None:
    today_tw = datetime.now(ZoneInfo("Asia/Taipei")).date()
    print(f"[Start] 台灣日期：{today_tw}")

    is_open, bench = check_market_open(today_tw)
    if not is_open:
        msg = f"今日（{today_tw}）台股休市或大盤資料尚未更新（最新日期：{bench.get('market_date', '無')}）。"
        print(msg)
        if os.environ.get("NOTIFY_ON_HOLIDAY", "false").lower() == "true":
            send_gmail(f"台股右側初篩 {today_tw}｜休市/未更新", msg, f"<p>{html.escape(msg)}</p>")
            send_telegram(msg)
        sys.exit(0)

    universe = load_universe()
    df_hits = run_screening(universe, bench)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUTPUT_DIR / f"screener_{bench['market_date'].replace('-', '')}.csv"
    df_hits.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[Done] 命中 {len(df_hits)} 檔，已輸出 {out_csv}")

    subject, text_body, html_body = build_reports(df_hits, bench)
    send_gmail(subject, text_body, html_body)
    send_telegram(text_body)


if __name__ == "__main__":
    main()
