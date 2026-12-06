import os
import re
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
import gspread
from google.oauth2.service_account import Credentials
from scraper import JCD_MAP, fetch_soup

JST = ZoneInfo("Asia/Tokyo")
SPREADSHEET_ID = "1bZyjRSr95vJcJKuJsfJRMaT1C0aEUKhT2JurhN7oPio"
WORKSHEET_NAME = "logs"
LOCAL_KEY_PATH = "service_account.json"

COLUMNS = [
    "記録日時", "hd", "jcd", "競艇場", "rno",
    "買い目", "AI的中確率(%)", "直前オッズ", "期待値(EV)",
    "投資額", "確定済", "着順結果", "的中", "払戻金"
]

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive"
]

def _get_worksheet():
    """ローカルのJSONキー、環境変数、またはStreamlit Secretsから認証してシートを取得"""
    creds = None
    if os.path.exists(LOCAL_KEY_PATH):
        creds = Credentials.from_service_account_file(LOCAL_KEY_PATH, scopes=SCOPES)
    elif os.environ.get("GCP_SERVICE_ACCOUNT_JSON"):
        info = json.loads(os.environ["GCP_SERVICE_ACCOUNT_JSON"])
        creds = Credentials.from_service_account_info(info, scopes=SCOPES)
    else:
        try:
            import streamlit as st
            if "gcp_service_account" in st.secrets:
                info = dict(st.secrets["gcp_service_account"])
                creds = Credentials.from_service_account_info(info, scopes=SCOPES)
        except Exception:
            pass

    if creds is None:
        raise FileNotFoundError(
            "認証情報が見つかりません。ローカル実行時はフォルダ内に 'service_account.json' を配置してください。"
        )

    client = gspread.authorize(creds)
    sh = client.open_by_key(SPREADSHEET_ID)
    try:
        ws = sh.worksheet(WORKSHEET_NAME)
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=WORKSHEET_NAME, rows=2000, cols=len(COLUMNS))
        ws.append_row(COLUMNS, value_input_option="RAW")
    return ws

def _read_all_df(ws=None) -> pd.DataFrame:
    if ws is None:
        ws = _get_worksheet()
    records = ws.get_all_values()
    if len(records) <= 1:
        if len(records) == 0:
            ws.append_row(COLUMNS, value_input_option="RAW")
        return pd.DataFrame(columns=COLUMNS)

    header = records[0]
    rows = records[1:]
    df = pd.DataFrame(rows, columns=header)
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[COLUMNS]

    if df.empty:
        return df

    df["hd"] = df["hd"].astype(str).str.strip()
    df["jcd"] = df["jcd"].astype(str).str.strip().str.zfill(2)
    df["rno"] = pd.to_numeric(df["rno"], errors="coerce").fillna(0).astype(int)
    df["AI的中確率(%)"] = pd.to_numeric(df["AI的中確率(%)"], errors="coerce").fillna(0.0)
    df["直前オッズ"] = pd.to_numeric(df["直前オッズ"], errors="coerce").fillna(0.0)
    df["期待値(EV)"] = pd.to_numeric(df["期待値(EV)"], errors="coerce").fillna(0.0)
    df["投資額"] = pd.to_numeric(df["投資額"], errors="coerce").fillna(0).astype(int)
    df["払戻金"] = pd.to_numeric(df["払戻金"], errors="coerce").fillna(0).astype(int)
    df["確定済"] = df["確定済"].astype(str).str.upper().isin(["TRUE", "1", "YES"])
    df["的中"] = df["的中"].astype(str).str.upper().isin(["TRUE", "1", "YES"])
    return df

def _write_all_df(ws, df: pd.DataFrame):
    ws.clear()
    if df.empty:
        ws.update([COLUMNS], value_input_option="RAW")
        return
    out = df[COLUMNS].copy()
    out["hd"] = out["hd"].astype(str)
    out["jcd"] = out["jcd"].astype(str).str.zfill(2)
    out["確定済"] = out["確定済"].apply(lambda x: "TRUE" if bool(x) else "FALSE")
    out["的中"] = out["的中"].apply(lambda x: "TRUE" if bool(x) else "FALSE")
    values = [COLUMNS] + out.fillna("").values.tolist()
    ws.update(values, value_input_option="RAW")

def get_today_active_venues(hd: str) -> list[str]:
    """指定日(YYYYMMDD)に開催されている場コード一覧を取得"""
    url = f"https://www.boatrace.jp/owpc/pc/race/index?hd={hd}"
    try:
        soup = fetch_soup(url)
        jcds = []
        for a in soup.find_all("a", href=True):
            m = re.search(r"jcd=(\d{2})", a["href"])
            if m and m.group(1) in JCD_MAP and m.group(1) not in jcds:
                jcds.append(m.group(1))
        return sorted(jcds)
    except Exception:
        return []

def get_race_result(hd: str, jcd: str, rno: int) -> dict:
    """レース結果ページから確定3連単の着順と100円あたり払戻金を取得"""
    jcd_pad = str(jcd).zfill(2)
    url = f"https://www.boatrace.jp/owpc/pc/race/raceresult?rno={int(rno)}&jcd={jcd_pad}&hd={hd}"
    try:
        soup = fetch_soup(url)
        for tr in soup.find_all("tr"):
            tds = tr.find_all("td")
            if not tds:
                continue
            row_text = tr.get_text(" ", strip=True)
            if "3連単" in row_text:
                combo = ""
                spans = tr.find_all("span", class_=re.compile(r"numberSet1_number"))
                if len(spans) >= 3:
                    nums = [s.get_text(strip=True) for s in spans[:3]]
                    if all(n in ["1", "2", "3", "4", "5", "6"] for n in nums):
                        combo = f"{nums[0]}-{nums[1]}-{nums[2]}"
                if not combo:
                    m_combo = re.search(r"([1-6])\s*[-－]\s*([1-6])\s*[-－]\s*([1-6])", row_text)
                    if m_combo:
                        combo = f"{m_combo.group(1)}-{m_combo.group(2)}-{m_combo.group(3)}"

                m_pay = re.search(r"[¥￥]\s*([\d,]+)", row_text)
                if not m_pay:
                    m_pay = re.search(r"([\d,]+)\s*円", row_text)

                if combo and m_pay:
                    payout = int(m_pay.group(1).replace(",", ""))
                    return {"finished": True, "combo": combo, "payout": payout}
        return {"finished": False}
    except Exception:
        return {"finished": False}

def get_existing_prediction(hd: str, jcd: str, rno: int) -> pd.DataFrame:
    ws = _get_worksheet()
    df = _read_all_df(ws)
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    jcd_pad = str(jcd).zfill(2)
    sub = df[(df["hd"] == str(hd)) & (df["jcd"] == jcd_pad) & (df["rno"] == int(rno))]
    return sub.copy()

def save_predictions(
    hd: str,
    jcd: str,
    rno: int,
    picks_df: pd.DataFrame,
    bet_unit: int = 100,
    force_overwrite: bool = False
) -> bool:
    if picks_df.empty:
        return False

    ws = _get_worksheet()
    df = _read_all_df(ws)
    jcd_pad = str(jcd).zfill(2)
    venue_name = JCD_MAP.get(jcd_pad, jcd_pad)

    if not df.empty:
        exists_mask = (df["hd"] == str(hd)) & (df["jcd"] == jcd_pad) & (df["rno"] == int(rno))
        if exists_mask.any():
            if not force_overwrite:
                return False
            df = df[~exists_mask].copy()

    now_str = datetime.now(JST).strftime("%Y-%m-%d %H:%M:%S")
    new_rows = []
    for _, row in picks_df.iterrows():
        new_rows.append([
            now_str,
            str(hd),
            jcd_pad,
            venue_name,
            int(rno),
            str(row["買い目"]),
            float(row["AI的中確率(%)"]),
            float(row["直前オッズ"]),
            float(row["期待値(EV)"]),
            int(bet_unit),
            "FALSE",
            "",
            "FALSE",
            0
        ])

    ws.append_rows(new_rows, value_input_option="RAW")
    return True

def settle_results() -> int:
    ws = _get_worksheet()
    df = _read_all_df(ws)
    if df.empty:
        return 0

    unsettled = df[~df["確定済"]]
    if unsettled.empty:
        return 0

    targets = unsettled[["hd", "jcd", "rno"]].drop_duplicates()
    updated_races = 0

    for _, t in targets.iterrows():
        hd, jcd, rno = str(t["hd"]), str(t["jcd"]).zfill(2), int(t["rno"])
        res = get_race_result(hd, jcd, rno)
        if not res.get("finished"):
            continue

        win_combo = res["combo"]
        payout_per_100 = int(res["payout"])

        mask = (df["hd"] == hd) & (df["jcd"] == jcd) & (df["rno"] == rno)
        df.loc[mask, "確定済"] = True
        df.loc[mask, "着順結果"] = win_combo

        hit_mask = mask & (df["買い目"] == win_combo)
        df.loc[hit_mask, "的中"] = True
        df.loc[hit_mask, "払戻金"] = (df.loc[hit_mask, "投資額"] / 100 * payout_per_100).astype(int)
        updated_races += 1

    if updated_races > 0:
        _write_all_df(ws, df)

    return updated_races

def get_venue_stats() -> tuple[pd.DataFrame, pd.DataFrame]:
    ws = _get_worksheet()
    df = _read_all_df(ws)
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    settled = df[df["確定済"]].copy()
    if settled.empty:
        return pd.DataFrame(), df

    race_grp = settled.groupby(["hd", "jcd", "競艇場", "rno"], as_index=False).agg(
        点数=("買い目", "count"),
        投資額=("投資額", "sum"),
        払戻額=("払戻金", "sum"),
        的中=("的中", "any")
    )

    venue_grp = race_grp.groupby(["jcd", "競艇場"], as_index=False).agg(
        予想レース数=("rno", "count"),
        購入総点数=("点数", "sum"),
        的中レース数=("的中", "sum"),
        総投資額=("投資額", "sum"),
        総払戻額=("払戻額", "sum")
    )

    venue_grp["レース的中率(%)"] = (venue_grp["的中レース数"] / venue_grp["予想レース数"] * 100).round(2)
    venue_grp["回収率(%)"] = (venue_grp["総払戻額"] / venue_grp["総投資額"] * 100).round(2)
    venue_grp["収支(円)"] = venue_grp["総払戻額"] - venue_grp["総投資額"]
    venue_grp = venue_grp.sort_values("回収率(%)", ascending=False).reset_index(drop=True)

    return venue_grp, df

def fetch_all_venues_daily_results(hd: str) -> pd.DataFrame:
    ws = _get_worksheet()
    log_df = _read_all_df(ws)
    if not log_df.empty:
        log_df = log_df[log_df["hd"] == str(hd)].copy()

    active_jcds = get_today_active_venues(hd)
    if not active_jcds:
        active_jcds = list(JCD_MAP.keys())

    tasks = []
    for jcd in active_jcds:
        jcd_pad = str(jcd).zfill(2)
        for rno in range(1, 13):
            tasks.append((jcd_pad, rno))

    results_map: dict[tuple[str, int], dict] = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_key = {
            executor.submit(get_race_result, str(hd), jcd_pad, rno): (jcd_pad, rno)
            for jcd_pad, rno in tasks
        }
        for future in as_completed(future_to_key):
            key = future_to_key[future]
            try:
                results_map[key] = future.result()
            except Exception:
                results_map[key] = {"finished": False}

    rows = []
    for jcd in active_jcds:
        jcd_pad = str(jcd).zfill(2)
        venue_name = JCD_MAP.get(jcd_pad, jcd_pad)
        for rno in range(1, 13):
            res = results_map.get((jcd_pad, rno), {"finished": False})
            win_combo = res.get("combo", "未確定") if res.get("finished") else "未確定"
            payout = f"{res.get('payout', 0):,}円" if res.get("finished") else "-"

            ai_picks_str = "－"
            ai_status = "記録なし"

            if not log_df.empty:
                sub = log_df[(log_df["jcd"] == jcd_pad) & (log_df["rno"] == rno)]
                if not sub.empty:
                    picks = sub["買い目"].tolist()
                    ai_picks_str = f"{len(picks)}点 ({', '.join(picks[:4])}{'...' if len(picks) > 4 else ''})"
                    if win_combo == "未確定":
                        ai_status = "結果待ち"
                    elif win_combo in picks:
                        ai_status = f"🎯 的中！({payout})"
                    else:
                        ai_status = "❌ 不的中"

            rows.append({
                "場コード": jcd_pad,
                "競艇場": venue_name,
                "R": f"{rno}R",
                "確定3連単": win_combo,
                "3連単払戻": payout,
                "AI予想点数": ai_picks_str,
                "AI的中判定": ai_status
            })

    return pd.DataFrame(rows)