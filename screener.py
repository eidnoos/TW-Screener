import csv
import html
import os
import re
import smtplib
import sys
import time
from datetime import datetime, timedelta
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

# 條件提醒：盤整區間帶量突破(盤中 or 收盤)糾結均線 (5, 10, 20, 60MA)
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

# 方案三（底端軌）：近 N 日突破後量縮回測 5MA/10MA 自動雷達
PULLBACK_LOOKBACK_DAYS = 5       # 往回追蹤近 5 個交易日內剛突破的標的
PULLBACK_MAX_VOL_VS_BRK = 0.75   # 今日成交量須縮至突破日成交量的 75% 以下（或量比 <= 0.95x）
PULLBACK_MA5_UPPER_PCT = 1.03    # 收盤不超過 5MA 上方 3%（避免抓到仍過熱的飆股）
PULLBACK_MA10_LOWER_PCT = 0.98   # 收盤不低於 10MA 下方 2%（確認支撐仍有效）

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
CHIP_REQUEST_SLEEP_SEC = 0.35    # FinMind 籌碼抓取間隔，避免觸發頻率限制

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
WATCHLIST_PATH = DATA_DIR / "watchlist.csv"


# ==============================================================================
# 1. 取得上市櫃普通股清單與手動追蹤池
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


def _safe_float(val) -> float | None:
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def load_watchlist() -> dict[str, dict]:
    """
    讀取手動精選追蹤池 data/watchlist.csv（防呆容錯：缺檔、空行、全形逗號皆不中斷排程）。
    預期欄位：code,note,breakout_price,stop_loss
    """
    if not WATCHLIST_PATH.exists():
        print(f"[Watchlist] 尚未建立 {WATCHLIST_PATH}，略過精選追蹤池。")
        return {}

    wl: dict[str, dict] = {}
    try:
        raw_text = WATCHLIST_PATH.read_text(encoding="utf-8-sig")
        lines = []
        for ln in raw_text.splitlines():
            clean = ln.strip()
            if not clean or clean.startswith("#"):
                continue
            lines.append(clean.replace("，", ","))

        if not lines:
            return {}

        reader = csv.DictReader(lines)
        for row in reader:
            code = str(row.get("code") or "").strip().zfill(4)
            if not re.fullmatch(r"\d{4}", code):
                continue
            wl[code] = {
                "code": code,
                "note": str(row.get("note") or "").strip(),
                "breakout_price": _safe_float(row.get("breakout_price")),
                "stop_loss": _safe_float(row.get("stop_loss")),
            }
        print(f"[Watchlist] 載入精選追蹤池：{len(wl)} 檔 ({', '.join(wl.keys())})")
    except Exception as e:
        print(f"[Watchlist] 讀取失敗（不影響主流程）：{e}")
    return wl


def _fetch_finmind_list() -> list[dict]:
    """透過 FinMind 公開資料集一次取得上市＋上櫃清單（對海外雲端伺服器穩定）。"""
    params = {"dataset": "TaiwanStockInfo"}
    token = os.environ.get("FINMIND_TOKEN", "").strip()
    if token:
        params["token"] = token

    resp = requests.get(
        "https://api.finmindtrade.com/api/v4/data",
        params=params,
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
        if code.startswith("00") or code.startswith("91"):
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
# 3. 單檔個股右側型態判定引擎（含精選池＋近5日回測雷達）
# ==============================================================================
def analyze_stock(df: pd.DataFrame, meta: dict, market_date_str: str, bench: dict) -> dict | None:
    if len(df) < 85:
        return None

    last_date_str = pd.to_datetime(df.index[-1]).strftime("%Y-%m-%d")
    if last_date_str != market_date_str:
        return None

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
    ma60_prev = float(ma60_s.iloc[-11])

    if not (close > ma20 and close > ma60 and ma20 >= ma60 * 0.98 and ma60 >= ma60_prev):
        return None

    rs_20d = (close / float(close_s.iloc[-21]) - 1) * 100 - bench["twii_ret_20d"]
    rs_60d = (close / float(close_s.iloc[-61]) - 1) * 100 - bench["twii_ret_60d"]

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
        df_w = df.resample("W-FRI").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        ).dropna()
        past_w = df_w.iloc[:-1] if len(df_w) >= 2 else df_w

        for label, w_bars, min_mult in WEEKLY_WINDOWS:
            if len(past_w) < w_bars:
                continue
            w_high = float(past_w["High"].tail(w_bars).max())
            if close > w_high and prev_close <= w_high and vol_ok(min_mult):
                category = "型態一_區間新高"
                breakout_label = f"{label}週K突破"
                break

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
    """獨立條件提醒：盤整區間內，帶量突破(盤中 or 收盤)糾結均線 (5, 10, 20, 60MA)。"""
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

    turnover_twd = close * vol
    if not (
        turnover_twd >= MIN_TURNOVER_TWD
        or (vol >= MIN_VOLUME_SHARES and turnover_twd >= MIN_TURNOVER_FLOOR_TWD)
    ):
        return None

    daily_ret_pct = (close / prev_close - 1) * 100
    is_limit_up_lock = (daily_ret_pct >= 9.4) and (abs(high - low) / max(close, 1e-6) < 0.002)
    vol_ma20 = float(past["Volume"].astype(float).tail(20).mean())
    if vol_ma20 <= 0:
        return None
    vol_ratio = vol / vol_ma20
    if not ((vol_ratio >= TANGLE_MIN_VOL_RATIO) or (is_limit_up_lock and vol_ratio >= 0.8)):
        return None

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

    prev_ma_max = float(ma_max.iloc[-2])
    ma_max_now = float(ma_max.iloc[-1])
    if pd.isna(prev_ma_max) or pd.isna(ma_max_now) or prev_close > prev_ma_max * 1.005:
        return None

    is_close_break = (
        close > ma_max_now
        and daily_ret_pct >= TANGLE_CLOSE_MIN_RET_PCT
        and close >= open_ * 0.995
    )
    is_intraday_break = (
        high > ma_max_now
        and close <= ma_max_now
        and daily_ret_pct >= TANGLE_HIGH_MIN_RET_PCT
    )
    if not (is_close_break or is_intraday_break):
        return None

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


def analyze_watchlist_stock(
    df: pd.DataFrame, meta: dict, wl_item: dict, market_date_str: str
) -> dict | None:
    """方案三（頂端軌）：針對手動精選池計算均線位階、停損距離與買點／警示燈號。"""
    if len(df) < 25:
        return None

    close_s = df["Close"].astype(float)
    vol_s = df["Volume"].astype(float)
    close = float(close_s.iloc[-1])
    prev_close = float(close_s.iloc[-2])
    vol = float(vol_s.iloc[-1])
    turnover_twd = close * vol
    daily_ret_pct = (close / prev_close - 1) * 100 if prev_close > 0 else 0.0

    vol_ma20 = float(vol_s.iloc[:-1].tail(20).mean())
    vol_ratio = vol / vol_ma20 if vol_ma20 > 0 else 0.0

    ma5 = float(close_s.rolling(5).mean().iloc[-1])
    ma10 = float(close_s.rolling(10).mean().iloc[-1])
    ma20 = float(close_s.rolling(20).mean().iloc[-1])

    dist_ma5 = (close / ma5 - 1) * 100
    dist_ma20 = (close / ma20 - 1) * 100

    brk_px = wl_item.get("breakout_price")
    stop_px = wl_item.get("stop_loss")
    since_brk_pct = (close / brk_px - 1) * 100 if (brk_px and brk_px > 0) else None
    to_stop_pct = (close / stop_px - 1) * 100 if (stop_px and stop_px > 0) else None

    if stop_px and close <= stop_px:
        status = "🔴 觸及/跌破停損"
    elif close < ma10:
        status = "🟠 跌破10MA警戒"
    elif vol_ratio <= 0.85 and ma10 * 0.99 <= close <= ma5 * 1.025:
        status = "🟡 量縮回測買點區"
    elif dist_ma20 >= 25.0:
        status = "⚠️ 20D高乖離過熱"
    elif close >= ma5:
        status = "🟢 穩守5MA續攻"
    else:
        status = "⚪ 5MA～10MA間換手"

    data_date = pd.to_datetime(df.index[-1]).strftime("%Y-%m-%d")
    stale_note = f" (資料:{data_date})" if data_date != market_date_str else ""

    return {
        "code": meta["code"],
        "name": meta["name"],
        "industry": meta["industry"],
        "note": wl_item.get("note", ""),
        "close": round(close, 2),
        "ret_pct": round(daily_ret_pct, 2),
        "turnover_亿": round(turnover_twd / 1e8, 2),
        "vol_lots": int(round(vol / 1000)),
        "vol_ratio": round(vol_ratio, 2),
        "ma5": round(ma5, 2),
        "ma10": round(ma10, 2),
        "dist_ma5": round(dist_ma5, 1),
        "breakout_price": brk_px,
        "since_brk_pct": round(since_brk_pct, 1) if since_brk_pct is not None else None,
        "stop_loss": stop_px,
        "to_stop_pct": round(to_stop_pct, 1) if to_stop_pct is not None else None,
        "status": status + stale_note,
        "hit_stop": bool(stop_px and close <= stop_px),
    }


def analyze_recent_pullback(
    df: pd.DataFrame, meta: dict, market_date_str: str, bench: dict
) -> dict | None:
    """
    方案三（底端軌）：自動捕捉近 5 日內曾突破，且今日「結構未破＋量縮回測 5MA/10MA」的二次買點。
    先做今日快速預篩以維持全市場掃描速度。
    """
    if len(df) < 90 + PULLBACK_LOOKBACK_DAYS:
        return None

    last_date_str = pd.to_datetime(df.index[-1]).strftime("%Y-%m-%d")
    if last_date_str != market_date_str:
        return None

    close_s = df["Close"].astype(float)
    vol_s = df["Volume"].astype(float)
    close = float(close_s.iloc[-1])
    vol = float(vol_s.iloc[-1])
    prev_close = float(close_s.iloc[-2])

    ma5 = float(close_s.rolling(5).mean().iloc[-1])
    ma10 = float(close_s.rolling(10).mean().iloc[-1])
    ma20 = float(close_s.rolling(20).mean().iloc[-1])
    ma60_s = close_s.rolling(60).mean()
    ma60 = float(ma60_s.iloc[-1])
    ma60_prev = float(ma60_s.iloc[-11])

    # 今日快速預篩：多頭結構完整＋股價拉回至 5MA/10MA 附近＋近 5 日曾達流動性底線
    if not (close >= ma20 and close >= ma60 and ma60 >= ma60_prev):
        return None
    if not (ma10 * PULLBACK_MA10_LOWER_PCT <= close <= ma5 * PULLBACK_MA5_UPPER_PCT):
        return None

    recent_turnover_max = float(
        (close_s.iloc[-(PULLBACK_LOOKBACK_DAYS + 1):-1] * vol_s.iloc[-(PULLBACK_LOOKBACK_DAYS + 1):-1]).max()
    )
    if recent_turnover_max < MIN_TURNOVER_FLOOR_TWD:
        return None

    vol_ma20 = float(vol_s.iloc[:-1].tail(20).mean())
    vol_ratio = vol / vol_ma20 if vol_ma20 > 0 else 0.0
    daily_ret_pct = (close / prev_close - 1) * 100 if prev_close > 0 else 0.0

    # 往回檢查 t-1 ~ t-5 是否曾出現有效突破（取最近一次）
    for k in range(1, PULLBACK_LOOKBACK_DAYS + 1):
        df_past = df.iloc[:-k]
        past_date_str = pd.to_datetime(df_past.index[-1]).strftime("%Y-%m-%d")

        hit = analyze_stock(df_past, meta, past_date_str, bench)
        if not (hit and hit["category"] in MAIN_BREAKOUT_CATEGORIES):
            t_hit = analyze_tangle_breakout(df_past, meta, past_date_str, bench)
            hit = t_hit if (t_hit and t_hit["category"] == "提醒_糾結均線突破(收盤)") else None

        if not hit:
            continue

        brk_close = float(df_past["Close"].iloc[-1])
        brk_low = float(df_past["Low"].iloc[-1])
        brk_vol = float(df_past["Volume"].iloc[-1])

        # 確認結構未破（未收破突破日低點）且今日明顯量縮
        if close < brk_low * 0.99:
            return None
        vol_vs_brk = vol / brk_vol if brk_vol > 0 else 9.9
        if not (vol_vs_brk <= PULLBACK_MAX_VOL_VS_BRK or vol_ratio <= 0.95):
            return None

        since_brk_pct = (close / brk_close - 1) * 100
        dist_ma5 = (close / ma5 - 1) * 100
        short_sig = hit["signal"].split("｜")[0]

        return {
            "code": meta["code"],
            "name": meta["name"],
            "industry": meta["industry"],
            "close": round(close, 2),
            "ret_pct": round(daily_ret_pct, 2),
            "turnover_亿": round(close * vol / 1e8, 2),
            "vol_lots": int(round(vol / 1000)),
            "vol_ratio": round(vol_ratio, 2),
            "brk_date": past_date_str[5:],  # MM-DD
            "days_ago": k,
            "brk_close": round(brk_close, 2),
            "brk_low": round(brk_low, 2),
            "since_brk_pct": round(since_brk_pct, 1),
            "vol_vs_brk_pct": round(vol_vs_brk * 100, 0),
            "ma5": round(ma5, 2),
            "ma10": round(ma10, 2),
            "dist_ma5": round(dist_ma5, 1),
            "brk_signal": short_sig,
        }

    return None


# ==============================================================================
# 4. FinMind 自動抓取三大法人與融資融券籌碼（僅抓最終命中名單）
# ==============================================================================
def _finmind_get(dataset: str, stock_id: str, start_date: str) -> list[dict]:
    params = {
        "dataset": dataset,
        "data_id": stock_id,
        "start_date": start_date,
    }
    token = os.environ.get("FINMIND_TOKEN", "").strip()
    if token:
        params["token"] = token

    resp = requests.get(
        "https://api.finmindtrade.com/api/v4/data",
        params=params,
        timeout=REQUEST_TIMEOUT,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    resp.raise_for_status()
    payload = resp.json()
    return payload.get("data", []) or []


def fetch_chip_for_codes(
    codes: list[str], vol_lots_map: dict[str, int], market_date_str: str
) -> dict[str, dict]:
    """僅針對篩出與追蹤池的少數標的抓取三大法人（外/投/自 + 5D/20D）與融資融券。"""
    unique_codes = sorted(set(codes))
    if not unique_codes:
        return {}

    print(f"[Chips] 開始從 FinMind 抓取 {len(unique_codes)} 檔籌碼（法人＋資券）...")
    end_dt = datetime.strptime(market_date_str, "%Y-%m-%d").date()
    start_inst = (end_dt - timedelta(days=45)).strftime("%Y-%m-%d")
    start_margin = (end_dt - timedelta(days=20)).strftime("%Y-%m-%d")

    chips_map: dict[str, dict] = {}
    for code in unique_codes:
        inst_html = "法人: 暫缺"
        inst_text = "法人暫缺"
        margin_html = "資券: 暫缺"
        margin_text = "資券暫缺"

        # 1) 三大法人買賣超（單位：股 → 除以 1000 轉為張）
        try:
            rows = _finmind_get("TaiwanStockInstitutionalInvestorsBuySell", code, start_inst)
            if rows:
                df_i = pd.DataFrame(rows)
                df_i["net_lots"] = (
                    pd.to_numeric(df_i["buy"], errors="coerce").fillna(0)
                    - pd.to_numeric(df_i["sell"], errors="coerce").fillna(0)
                ) / 1000.0

                def _bucket(name: str) -> str:
                    n = str(name or "")
                    if n.startswith("Foreign"):
                        return "foreign"
                    if n == "Investment_Trust":
                        return "trust"
                    if n.startswith("Dealer"):
                        return "dealer"
                    return "other"

                df_i["bucket"] = df_i["name"].map(_bucket)
                piv = df_i.pivot_table(
                    index="date", columns="bucket", values="net_lots", aggfunc="sum", fill_value=0.0
                ).sort_index()
                for col in ("foreign", "trust", "dealer"):
                    if col not in piv.columns:
                        piv[col] = 0.0
                piv["total"] = piv["foreign"] + piv["trust"] + piv["dealer"]

                last_d = str(piv.index[-1])
                f1 = int(round(piv["foreign"].iloc[-1]))
                t1 = int(round(piv["trust"].iloc[-1]))
                d1 = int(round(piv["dealer"].iloc[-1]))
                tot1 = int(round(piv["total"].iloc[-1]))
                tot5 = int(round(piv["total"].tail(5).sum()))
                tot20 = int(round(piv["total"].tail(20).sum()))

                vol_lots = vol_lots_map.get(code, 0)
                pct_str = ""
                if last_d == market_date_str and vol_lots > 0:
                    pct = tot1 / vol_lots * 100.0
                    pct_str = f", 占量{pct:+.0f}%"

                lag_tag = "" if last_d == market_date_str else f"[{last_d[5:]}]"
                inst_html = (
                    f"{lag_tag}外{f1:+d} 投{t1:+d} 自{d1:+d}<br>"
                    f"<span style='color:#4a5568;'>合計<b>{tot1:+d}</b>{pct_str}｜5D:{tot5:+d}｜20D:{tot20:+d}</span>"
                )
                inst_text = (
                    f"法人({last_d[5:]}):外{f1:+d}/投{t1:+d}/自{d1:+d}"
                    f"(合{tot1:+d}{pct_str}, 5D{tot5:+d}, 20D{tot20:+d})"
                )
        except Exception as e:
            print(f"  [Chips] {code} 法人抓取失敗：{e}")

        time.sleep(CHIP_REQUEST_SLEEP_SEC)

        # 2) 融資融券（單位：張）
        try:
            m_rows = _finmind_get("TaiwanStockMarginPurchaseShortSale", code, start_margin)
            if m_rows:
                df_m = pd.DataFrame(m_rows).sort_values("date")
                last_m = df_m.iloc[-1]
                m_date = str(last_m["date"])

                m_bal = int(round(float(last_m.get("MarginPurchaseTodayBalance", 0) or 0)))
                m_prev = int(round(float(last_m.get("MarginPurchaseYesterdayBalance", 0) or 0)))
                m_chg = m_bal - m_prev

                s_bal = int(round(float(last_m.get("ShortSaleTodayBalance", 0) or 0)))
                s_prev = int(round(float(last_m.get("ShortSaleYesterdayBalance", 0) or 0)))
                s_chg = s_bal - s_prev

                if len(df_m) >= 5:
                    m_5d_base = int(round(float(df_m.iloc[-5].get("MarginPurchaseYesterdayBalance", m_prev) or 0)))
                else:
                    m_5d_base = int(round(float(df_m.iloc[0].get("MarginPurchaseYesterdayBalance", m_prev) or 0)))
                m_5d_chg = m_bal - m_5d_base

                s_ratio = (s_bal / m_bal * 100.0) if m_bal > 0 else 0.0
                m_lag = "" if m_date == market_date_str else f"<span style='color:#b7791f;'>[{m_date[5:]}]</span>"
                m_lag_txt = m_date[5:] if m_date == market_date_str else f"{m_date[5:]}前日"

                margin_html = (
                    f"{m_lag}資{m_bal}({m_chg:+d}, 5D{m_5d_chg:+d})<br>"
                    f"<span style='color:#4a5568;'>券{s_bal}({s_chg:+d})｜券資{s_ratio:.1f}%</span>"
                )
                margin_text = (
                    f"資券({m_lag_txt}):資{m_bal}({m_chg:+d},5D{m_5d_chg:+d})"
                    f"/券{s_bal}({s_chg:+d})/券資{s_ratio:.1f}%"
                )
            else:
                margin_html = "<span style='color:#718096;'>無資券資格/資料</span>"
                margin_text = "無資券資料"
        except Exception as e:
            print(f"  [Chips] {code} 資券抓取失敗：{e}")

        chips_map[code] = {
            "inst_html": inst_html,
            "margin_html": margin_html,
            "text": f"{inst_text}｜{margin_text}",
        }
        time.sleep(CHIP_REQUEST_SLEEP_SEC)

    return chips_map


# ==============================================================================
# 5. 批次下載全市場與執行雙軌篩選
# ==============================================================================
def run_screening(
    universe: pd.DataFrame, bench: dict, watchlist: dict[str, dict]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tickers = universe["ticker"].tolist()
    meta_map = universe.set_index("ticker").to_dict(orient="index")
    market_date_str = bench["market_date"]

    results = []
    wl_results = []
    pullback_results = []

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
                if len(sub) < 25:
                    continue

                meta = meta_map[t]
                code = meta["code"]

                # 1) 頂端軌：手動精選追蹤池（不受流動性/突破濾網限制，強制每日報到）
                if code in watchlist:
                    wl_res = analyze_watchlist_stock(sub, meta, watchlist[code], market_date_str)
                    if wl_res:
                        wl_results.append(wl_res)

                if len(sub) < 85:
                    continue

                # 2) 今日主策略與糾結突破
                res = analyze_stock(sub, meta, market_date_str, bench)
                if res:
                    results.append(res)

                tangle_res = analyze_tangle_breakout(sub, meta, market_date_str, bench)
                if tangle_res:
                    results.append(tangle_res)

                # 3) 底端軌：近 5 日突破量縮回測雷達（自動排除精選池與今日已突破標的）
                already_covered = (
                    (code in watchlist)
                    or (res is not None and res["category"] in MAIN_BREAKOUT_CATEGORIES)
                    or (tangle_res is not None and tangle_res["category"] == "提醒_糾結均線突破(收盤)")
                )
                if not already_covered:
                    pb_res = analyze_recent_pullback(sub, meta, market_date_str, bench)
                    if pb_res:
                        pullback_results.append(pb_res)
            except Exception:
                continue

        time.sleep(CHUNK_SLEEP_SEC)

    df_hits = (
        pd.DataFrame(results)
        .sort_values(by=["category", "rs_20d", "vol_ratio"], ascending=[True, False, False])
        .reset_index(drop=True)
        if results
        else pd.DataFrame()
    )
    df_wl = (
        pd.DataFrame(wl_results)
        .sort_values(by=["hit_stop", "code"], ascending=[False, True])
        .reset_index(drop=True)
        if wl_results
        else pd.DataFrame()
    )
    df_pb = (
        pd.DataFrame(pullback_results)
        .sort_values(by=["days_ago", "vol_vs_brk_pct"], ascending=[True, True])
        .reset_index(drop=True)
        if pullback_results
        else pd.DataFrame()
    )
    return df_hits, df_wl, df_pb


# ==============================================================================
# 6. 報表產生（HTML Email + 純文字 Gemini 貼上區，含雙軌與籌碼）
# ==============================================================================
def build_reports(
    df_hits: pd.DataFrame,
    df_wl: pd.DataFrame,
    df_pb: pd.DataFrame,
    chips_map: dict[str, dict],
    bench: dict,
) -> tuple[str, str, str]:
    d = bench["market_date"]

    if not df_hits.empty:
        tangle_mask = df_hits["category"].str.startswith("提醒_糾結均線突破")
        main_cnt = int((~tangle_mask).sum())
        tangle_cnt = int(tangle_mask.sum())
    else:
        main_cnt = 0
        tangle_cnt = 0

    pb_cnt = len(df_pb)
    stop_alerts = int(df_wl["hit_stop"].sum()) if not df_wl.empty else 0

    subject = f"台股右側滾水區初篩 {d}｜命中 {main_cnt} 檔"
    if tangle_cnt > 0:
        subject += f"｜糾結 {tangle_cnt} 檔"
    if pb_cnt > 0:
        subject += f"｜回測買點 {pb_cnt} 檔"
    if stop_alerts > 0:
        subject += f"｜⚠️追蹤觸停損 {stop_alerts} 檔"

    rebalance_warn = ""
    if bench["is_rebalance_day"]:
        rebalance_warn = "⚠️ 今日適逢季月第三個週五（留意富時/指數調整與期權結算之尾盤被動量雜訊）"

    ma_status = (
        f"月線 {'站上' if bench['above_ma20'] else '跌破'}（{bench['twii_ma20']}）｜"
        f"季線 {'站上' if bench['above_ma60'] else '跌破'}（{bench['twii_ma60']}）"
    )

    def _chip_cell(code: str) -> str:
        c = chips_map.get(code)
        if not c:
            return "<span style='color:#718096;'>—</span>"
        return f"<div style='font-size:11.5px;line-height:1.35;'>{c['inst_html']}<br>{c['margin_html']}</div>"

    def _chip_txt(code: str) -> str:
        c = chips_map.get(code)
        return c["text"] if c else "籌碼暫缺"

    gemini_paste_lines = [
        f"以下是 {d} Python 全市場初篩（含精選追蹤池、近5日量縮回測與 FinMind 法人/資券籌碼）名單，請幫我做：1. 往外畫圈族群共振分析（同產業→同集團→大題材）、2. 依附上之三大法人與融資券數據判讀籌碼結構、3. 營收催化劑與被動換倉雜訊排雷。",
        f"大盤：加權收 {bench['twii_close']} ({bench['twii_chg_pct']:+.2f}%)，{ma_status}",
    ]
    if rebalance_warn:
        gemini_paste_lines.append(rebalance_warn)

    # --- 區塊 0（頂端軌）：手動精選口袋追蹤池 ---
    wl_html = ""
    if not df_wl.empty:
        wl_rows = ""
        gemini_paste_lines.append(f"\n【🎯 精選追蹤池日報（watchlist.csv）】({len(df_wl)} 檔)")
        for _, r in df_wl.iterrows():
            brk_str = (
                f"{r['breakout_price']} ({r['since_brk_pct']:+.1f}%)"
                if pd.notna(r["breakout_price"])
                else "—"
            )
            stop_str = (
                f"{r['stop_loss']} (距{r['to_stop_pct']:+.1f}%)"
                if pd.notna(r["stop_loss"])
                else "—"
            )
            row_bg = "#fff5f5" if r["hit_stop"] else "#ffffff"
            wl_rows += (
                f"<tr style='background:{row_bg};'>"
                f"<td><b>{r['code']} {html.escape(r['name'])}</b><br>"
                f"<span style='font-size:11px;color:#4a5568;'>{html.escape(r['note'])}</span></td>"
                f"<td align='right'>{r['close']}<br>({r['ret_pct']:+.2f}%)</td>"
                f"<td align='right'>{r['turnover_亿']}億<br>{r['vol_ratio']}x</td>"
                f"<td align='right'>5M:{r['ma5']} ({r['dist_ma5']:+.1f}%)<br>10M:{r['ma10']}</td>"
                f"<td align='right'>破:{brk_str}<br>損:{stop_str}</td>"
                f"<td><b>{html.escape(r['status'])}</b></td>"
                f"<td>{_chip_cell(r['code'])}</td>"
                f"</tr>"
            )
            gemini_paste_lines.append(
                f"{r['code']} {r['name']}({r['note']})｜收 {r['close']} ({r['ret_pct']:+.2f}%)｜量比 {r['vol_ratio']}x｜成交額 {r['turnover_亿']}億｜5MA {r['ma5']}({r['dist_ma5']:+.1f}%)/10MA {r['ma10']}｜損:{stop_str}｜{r['status']}｜{_chip_txt(r['code'])}"
            )

        wl_html = f"""
        <h3 style="margin-top:18px;border-bottom:2px solid #2f855a;padding-bottom:4px;color:#22543d;">🎯 精選追蹤池日報（{len(df_wl)} 檔）</h3>
        <table border="1" cellpadding="6" cellspacing="0" style="border-collapse:collapse;width:100%;font-size:12.5px;border-color:#ddd;">
          <thead style="background:#f0fff4;">
            <tr>
              <th>代號/備註</th><th>收盤/漲跌</th><th>成交額/量比</th>
              <th>均線位階</th><th>突破/停損</th><th>狀態</th><th>法人與資券籌碼</th>
            </tr>
          </thead>
          <tbody>{wl_rows}</tbody>
        </table>
        """

    # --- 族群共振統計（僅計算今日已突破三類）---
    sector_html_rows = ""
    if not df_hits.empty:
        brk = df_hits[df_hits["category"].isin(MAIN_BREAKOUT_CATEGORIES)]
        if not brk.empty:
            grp = (
                brk.groupby("industry")
                .agg(count=("code", "count"), stocks=("name", lambda s: "、".join(s)))
                .sort_values("count", ascending=False)
                .reset_index()
            )
            for _, row in grp.iterrows():
                tag = "🔥 族群共振候選" if row["count"] >= 2 else "個股單飛"
                sector_html_rows += (
                    f"<tr><td>{html.escape(row['industry'])}</td>"
                    f"<td align='center'><b>{row['count']}</b></td>"
                    f"<td>{tag}</td>"
                    f"<td>{html.escape(row['stocks'])}</td></tr>"
                )

    # --- 今日主策略與糾結突破 ---
    sections = [
        ("型態三_第二段滾水區", "型態三：歷史高後盤整再突破（第二段獲利滾水區）"),
        ("型態二_歷史新高", "型態二：歷史新高（ATH）"),
        ("型態一_區間新高", "型態一：日/週 K 橫盤區間新高（含週期分級）"),
        ("前兆_帶量測試上緣", "創高前兆：橫盤區間內帶量測試上緣"),
        ("提醒_糾結均線突破(收盤)", "條件提醒：盤整帶量突破糾結均線（5/10/20/60MA・收盤站上）"),
        ("提醒_糾結均線突破(盤中)", "條件提醒：盤整帶量突破糾結均線（5/10/20/60MA・盤中突破未站穩）"),
    ]

    html_sections = ""
    for key, title in sections:
        sub = df_hits[df_hits["category"] == key] if not df_hits.empty else pd.DataFrame()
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
                f"<td><b>{r['code']} {html.escape(r['name'])}</b>{lock_badge}<br>"
                f"<span style='font-size:11px;color:#4a5568;'>{html.escape(r['industry'])}</span></td>"
                f"<td align='right'>{r['close']}<br>({r['ret_pct']:+.2f}%)</td>"
                f"<td align='right'>{r['turnover_亿']}億<br>{r['vol_ratio']}x</td>"
                f"<td align='right'>{r['coil_pct']}%<br>RS:{r['rs_20d']:+.1f}</td>"
                f"<td>{html.escape(r['signal'])}</td>"
                f"<td>{_chip_cell(r['code'])}</td>"
                f"</tr>"
            )
            gemini_paste_lines.append(
                f"{r['code']} {r['name']}｜{r['industry']}｜收 {r['close']} ({r['ret_pct']:+.2f}%)｜量比 {r['vol_ratio']}x｜成交額 {r['turnover_亿']}億｜{r['signal']}｜{_chip_txt(r['code'])}"
            )

        html_sections += f"""
        <h3 style="margin-top:20px;border-bottom:2px solid {border_color};padding-bottom:4px;">{title}（{len(sub)} 檔）</h3>
        <table border="1" cellpadding="6" cellspacing="0" style="border-collapse:collapse;width:100%;font-size:12.5px;border-color:#ddd;">
          <thead style="background:{thead_bg};">
            <tr>
              <th>代號/產業</th><th>收盤/漲跌</th><th>成交額/量比</th>
              <th>振幅/RS20</th><th>訊號</th><th>法人與資券籌碼</th>
            </tr>
          </thead>
          <tbody>{rows_html}</tbody>
        </table>
        """

    # --- 底端軌：近 5 日突破後量縮回測 5MA/10MA 雷達 ---
    pb_html = ""
    if not df_pb.empty:
        pb_rows = ""
        gemini_paste_lines.append(
            f"\n【🔄 近 {PULLBACK_LOOKBACK_DAYS} 日突破後量縮回測買點雷達（已排除追蹤池與今日重複）】({len(df_pb)} 檔)"
        )
        for _, r in df_pb.iterrows():
            pb_rows += (
                f"<tr>"
                f"<td><b>{r['code']} {html.escape(r['name'])}</b><br>"
                f"<span style='font-size:11px;color:#4a5568;'>{html.escape(r['industry'])}</span></td>"
                f"<td align='right'>{r['close']}<br>({r['ret_pct']:+.2f}%)</td>"
                f"<td align='right'>{r['turnover_亿']}億<br>量縮為破日{r['vol_vs_brk_pct']:.0f}%</td>"
                f"<td>{r['brk_date']} ({r['days_ago']}日前)<br>{html.escape(r['brk_signal'])}</td>"
                f"<td align='right'>破收:{r['brk_close']} ({r['since_brk_pct']:+.1f}%)<br>5M:{r['ma5']}({r['dist_ma5']:+.1f}%)/破低:{r['brk_low']}</td>"
                f"<td>{_chip_cell(r['code'])}</td>"
                f"</tr>"
            )
            gemini_paste_lines.append(
                f"{r['code']} {r['name']}｜{r['industry']}｜收 {r['close']} ({r['ret_pct']:+.2f}%)｜成交額 {r['turnover_亿']}億(量縮為破日{r['vol_vs_brk_pct']:.0f}%)｜{r['brk_date']}{r['brk_signal']}(破收{r['brk_close']},現{r['since_brk_pct']:+.1f}%,破低{r['brk_low']})｜5MA {r['ma5']}({r['dist_ma5']:+.1f}%)｜{_chip_txt(r['code'])}"
            )
        pb_html = f"""
        <h3 style="margin-top:22px;border-bottom:2px solid #805ad5;padding-bottom:4px;color:#553c9a;">🔄 近 {PULLBACK_LOOKBACK_DAYS} 日突破後量縮回測雷達（{len(df_pb)} 檔）</h3>
        <table border="1" cellpadding="6" cellspacing="0" style="border-collapse:collapse;width:100%;font-size:12.5px;border-color:#ddd;">
          <thead style="background:#faf5ff;">
            <tr>
              <th>代號/產業</th><th>收盤/漲跌</th><th>成交額/量縮度</th>
              <th>原突破日/型態</th><th>回測位階/防守低點</th><th>法人與資券籌碼</th>
            </tr>
          </thead>
          <tbody>{pb_rows}</tbody>
        </table>
        """
    else:
        pb_html = (
            f"<h3 style='margin-top:22px;border-bottom:2px solid #805ad5;padding-bottom:4px;color:#553c9a;'>"
            f"🔄 近 {PULLBACK_LOOKBACK_DAYS} 日突破後量縮回測雷達</h3>"
            f"<p style='color:#666;'>今日無符合條件之量縮回測標的。</p>"
        )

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
    <div style="font-family:-apple-system,BlinkMacSystemFont,'Noto Sans TC',sans-serif;color:#1a202c;max-width:960px;">
      <h2 style="margin-bottom:6px;">台股右側滾水區初篩報表（{d}）</h2>
      <p style="margin:4px 0;">
        <b>加權指數：</b>{bench['twii_close']}（{bench['twii_chg_pct']:+.2f}%）｜{ma_status}
      </p>
      {warn_html}
      {wl_html}
      {sector_html}
      {html_sections}
      {pb_html}
      <h3 style="margin-top:24px;">📋 直接複製貼給 Gemini 深度解讀</h3>
      <pre style="background:#f7fafc;border:1px solid #e2e8f0;padding:12px;font-size:12px;white-space:pre-wrap;">{html.escape(gemini_text)}</pre>
      <p style="color:#718096;font-size:11px;margin-top:16px;">
        資料源：價量採 yfinance 還原權息日 K；三大法人與融資融券採 FinMind 公開資料集（若當日資券尚未入庫將標示日期）。已套用方案 B 流動性（日成交額≥1億，或量≥1,000張且成交額≥5,000萬），並啟用方案三雙軌追蹤（watchlist.csv＋近 {PULLBACK_LOOKBACK_DAYS} 日量縮回測雷達）。
      </p>
    </div>
    """

    return subject, gemini_text, html_body


# ==============================================================================
# 7. 寄送 Gmail / Telegram 推播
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
    watchlist = load_watchlist()
    df_hits, df_wl, df_pb = run_screening(universe, bench, watchlist)

    # 彙整所有需抓取籌碼的唯一代號與今日成交張數
    target_codes: list[str] = []
    vol_lots_map: dict[str, int] = {}
    for df_part in (df_wl, df_hits, df_pb):
        if not df_part.empty:
            for _, row in df_part.iterrows():
                c = str(row["code"])
                target_codes.append(c)
                vol_lots_map[c] = int(row["vol_lots"])

    chips_map = fetch_chip_for_codes(target_codes, vol_lots_map, bench["market_date"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    date_tag = bench["market_date"].replace("-", "")
    df_hits.to_csv(OUTPUT_DIR / f"screener_{date_tag}.csv", index=False, encoding="utf-8-sig")
    if not df_wl.empty:
        df_wl.to_csv(OUTPUT_DIR / f"watchlist_{date_tag}.csv", index=False, encoding="utf-8-sig")
    if not df_pb.empty:
        df_pb.to_csv(OUTPUT_DIR / f"pullback_{date_tag}.csv", index=False, encoding="utf-8-sig")
    print(f"[Done] 初篩 {len(df_hits)} 檔｜追蹤池 {len(df_wl)} 檔｜量縮回測 {len(df_pb)} 檔")

    subject, text_body, html_body = build_reports(df_hits, df_wl, df_pb, chips_map, bench)
    send_gmail(subject, text_body, html_body)
    send_telegram(text_body)


if __name__ == "__main__":
    main()
