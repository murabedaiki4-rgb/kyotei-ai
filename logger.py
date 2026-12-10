import os
import re
import json
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
import gspread
from google.oauth2.service_account import Credentials
from scraper import JCD_MAP, fetch_soup

JST = ZoneInfo("Asia/Tokyo")
SPREADSHEET_ID = "1bZyjRSr95vJcJKuJsfJRMaT1C0aEUKhT2JurhN7oPio"
WORKSHEET_NAME = "logs"
RESULTS_SHEET = "results"        # 全レースの確定結果（3連単・払戻）。タブ4用
LOCAL_KEY_PATH = "service_account.json"
RESULT_COLUMNS = ["hd", "jcd", "競艇場", "rno", "3連単", "払戻金", "記録日時"]
RACEINFO_SHEET = "race_info"     # 判断材料（各艇の展示・チルト・進入など）。1レース1行、中身はJSON
RACEINFO_COLUMNS = ["hd", "jcd", "rno", "記録日時", "data"]
ARCHIVE_SHEET = "archive"        # 確定から一定期間たった記録の保管用。1レース1行（中身はJSON）
ARCHIVE_COLUMNS = ["hd", "jcd", "rno", "保管日時", "rows"]
ARCHIVE_AFTER_DAYS = 60          # この日数より前の確定済みの記録を archive に移す
_WS_CACHE: dict = {}

COLUMNS = [
    "記録日時", "hd", "jcd", "競艇場", "rno",
    "区分", "買い目", "AI的中確率(%)", "直前オッズ", "期待値(EV)",
    "投資額", "確定済", "着順結果", "的中", "払戻金",
    "買い目表記", "展開予想", "レースタイプ", "信頼度",
]

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive"
]

def _to_float2(val, default: float = 0.0) -> float:
    """あらゆる入力を安全なfloatに変換し、小数点2位に丸める"""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return round(float(default), 2)
    s = str(val).strip().translate(str.maketrans("０１２３４５６７８９．－＋", "0123456789.-+"))
    s = s.replace(",", "").replace("%", "").strip()
    if s == "" or s.lower() in {"nan", "none", "null", "-"}:
        return round(float(default), 2)
    try:
        num = float(s)
        if pd.isna(num) or not pd.api.types.is_number(num):
            return round(float(default), 2)
        return round(float(num), 2)
    except Exception:
        return round(float(default), 2)

def _to_int(val, default: int = 0) -> int:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return int(default)
    s = str(val).strip().translate(str.maketrans("０１２３４５６７８９－＋", "0123456789-+"))
    s = s.replace(",", "").strip()
    if s == "" or s.lower() in {"nan", "none", "null", "-"}:
        return int(default)
    try:
        return int(float(s))
    except Exception:
        return int(default)

def _get_client():
    """ローカルのJSONキー、環境変数、またはStreamlit Secretsから認証（1プロセスで1回だけ）"""
    if "client" in _WS_CACHE:
        return _WS_CACHE["client"]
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
    _WS_CACHE["client"] = gspread.authorize(creds)
    return _WS_CACHE["client"]


def _get_worksheet(name: str = WORKSHEET_NAME, columns: list = COLUMNS):
    if name in _WS_CACHE:
        return _WS_CACHE[name]
    sh = _get_client().open_by_key(SPREADSHEET_ID)
    try:
        ws = sh.worksheet(name)
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=name, rows=2000, cols=len(columns))
        ws.append_row(columns, value_input_option="RAW")
    _WS_CACHE[name] = ws
    return ws

def _read_all_df(ws=None) -> pd.DataFrame:
    if ws is None:
        ws = _get_worksheet()
    records = ws.get_all_values()
    if len(records) <= 1:
        if len(records) == 0:
            ws.append_row(COLUMNS, value_input_option="RAW")
        return pd.DataFrame(columns=COLUMNS)

    header = [str(h).strip() for h in records[0]]
    rows = records[1:]
    normalized_rows = []
    for r in rows:
        padded = list(r) + [""] * max(0, len(header) - len(r))
        normalized_rows.append(padded[:len(header)])

    df = _normalize_logs_df(pd.DataFrame(normalized_rows, columns=header))
    df.attrs["sheet_header"] = header
    return df


def _normalize_logs_df(df: pd.DataFrame) -> pd.DataFrame:
    """記録の型をそろえる（logs シート・archive シート共通）"""
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[COLUMNS].copy()
    if df.empty:
        return df

    df["hd"] = df["hd"].astype(str).str.strip()
    df["jcd"] = df["jcd"].astype(str).str.strip().str.zfill(2)
    df["rno"] = df["rno"].apply(lambda x: _to_int(x, 0))
    df["区分"] = df["区分"].astype(str).str.strip().replace("", "本線")
    df["買い目"] = df["買い目"].astype(str).str.strip()
    df["AI的中確率(%)"] = df["AI的中確率(%)"].apply(lambda x: _to_float2(x, 0.0))
    df["直前オッズ"] = df["直前オッズ"].apply(lambda x: _to_float2(x, 0.0))
    df["期待値(EV)"] = df["期待値(EV)"].apply(lambda x: _to_float2(x, 0.0))
    df["投資額"] = df["投資額"].apply(lambda x: _to_int(x, 0))
    df["払戻金"] = df["払戻金"].apply(lambda x: _to_int(x, 0))
    df["確定済"] = df["確定済"].astype(str).str.strip().str.upper().isin(["TRUE", "1", "YES"])
    df["的中"] = df["的中"].astype(str).str.strip().str.upper().isin(["TRUE", "1", "YES"])
    for c in ["買い目表記", "展開予想", "レースタイプ", "信頼度"]:
        df[c] = df[c].astype(str).fillna("")
    return df


def read_logs() -> pd.DataFrame:
    """記録シート全体を読み込む（アプリ側でキャッシュして使う）"""
    return _read_all_df()


def read_results() -> pd.DataFrame:
    ws = _get_worksheet(RESULTS_SHEET, RESULT_COLUMNS)
    records = ws.get_all_values()
    if len(records) <= 1:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    df = pd.DataFrame([r[:len(RESULT_COLUMNS)] + [""] * max(0, len(RESULT_COLUMNS) - len(r)) for r in records[1:]],
                      columns=RESULT_COLUMNS)
    df["hd"] = df["hd"].astype(str).str.strip()
    df["jcd"] = df["jcd"].astype(str).str.strip().str.zfill(2)
    df["rno"] = df["rno"].apply(lambda x: _to_int(x, 0))
    df["払戻金"] = df["払戻金"].apply(lambda x: _to_int(x, 0))
    return df.drop_duplicates(["hd", "jcd", "rno"], keep="last").reset_index(drop=True)


def save_race_info(hd: str, jcd: str, rno: int, boats: list[dict]) -> None:
    """判断材料を1レース1行で保存（中身は各艇の情報のJSON）"""
    ws = _get_worksheet(RACEINFO_SHEET, RACEINFO_COLUMNS)
    now_str = datetime.now(JST).strftime("%Y-%m-%d %H:%M:%S")
    ws.append_rows([[str(hd), str(jcd).zfill(2), int(rno), now_str, json.dumps(boats, ensure_ascii=False)]],
                   value_input_option="RAW")


def read_race_info() -> dict:
    """{(hd, jcd, rno): [各艇の情報...]}"""
    ws = _get_worksheet(RACEINFO_SHEET, RACEINFO_COLUMNS)
    out = {}
    for r in ws.get_all_values()[1:]:
        if len(r) < 5:
            continue
        try:
            out[(str(r[0]).strip(), str(r[1]).strip().zfill(2), _to_int(r[2], 0))] = json.loads(r[4])
        except Exception:
            continue
    return out


def archive_old_logs(days: int = ARCHIVE_AFTER_DAYS) -> int:
    """確定済みで days 日より前の記録を archive シートへ移す（1レース1行に圧縮）。
    先に archive へ書いてから logs の行を消す。すでに archive にあるレースは二重に書かない。
    戻り値: 移したレース数"""
    ws = _get_worksheet()
    df = _read_all_df(ws)
    if df.empty:
        return 0
    cutoff = (datetime.now(JST) - timedelta(days=days)).strftime("%Y%m%d")
    old_mask = (df["hd"] < cutoff) & df["確定済"]
    # 同じレースの中に未確定の行が残っていたら、そのレースは移さない
    race_key = df["hd"] + "_" + df["jcd"] + "_" + df["rno"].astype(str)
    unsettled_races = set(race_key[~df["確定済"]])
    old_mask &= ~race_key.isin(unsettled_races)
    if not old_mask.any():
        return 0

    aws = _get_worksheet(ARCHIVE_SHEET, ARCHIVE_COLUMNS)
    done = {(r[0], r[1].zfill(2), _to_int(r[2], 0)) for r in aws.get_all_values()[1:] if len(r) >= 3}
    now_str = datetime.now(JST).strftime("%Y-%m-%d %H:%M:%S")
    new_rows = []
    old = df[old_mask]
    for (hd, jcd, rno), g in old.groupby(["hd", "jcd", "rno"], sort=True):
        if (hd, jcd, int(rno)) in done:
            continue
        recs = g.drop(columns=["hd", "jcd", "rno"]).to_dict("records")
        for r in recs:
            r["確定済"] = bool(r["確定済"])
            r["的中"] = bool(r["的中"])
        new_rows.append([hd, jcd, int(rno), now_str, json.dumps(recs, ensure_ascii=False, default=str)])
    if new_rows:
        aws.append_rows(new_rows, value_input_option="RAW")

    # logs から削除（下の行から順に、連続した範囲ごとに消す）
    idx = sorted(old.index.tolist())
    blocks, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i == prev + 1:
            prev = i
            continue
        blocks.append((start, prev))
        start = prev = i
    blocks.append((start, prev))
    for a, b in reversed(blocks):
        ws.delete_rows(a + 2, b + 2)  # シートの行番号 = 0始まりの位置 + 2（見出しの分）
    return old.groupby(["hd", "jcd", "rno"]).ngroups


def read_archive() -> pd.DataFrame:
    """archive シートを1点1行の形に戻して返す（列は logs と同じ）"""
    ws = _get_worksheet(ARCHIVE_SHEET, ARCHIVE_COLUMNS)
    rows = []
    for r in ws.get_all_values()[1:]:
        if len(r) < 5:
            continue
        try:
            recs = json.loads(r[4])
        except Exception:
            continue
        for rec in recs:
            rec.update({"hd": str(r[0]).strip(), "jcd": str(r[1]).strip().zfill(2), "rno": r[2]})
            rows.append(rec)
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(rows)
    for c in ["確定済", "的中"]:
        df[c] = df[c].map(lambda v: "TRUE" if v in (True, "True", "TRUE", 1, "1") else "FALSE")
    return _normalize_logs_df(df.astype(str))


def _col_letter(idx0: int) -> str:
    s = ""
    n = idx0 + 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s

def _write_all_df(ws, df: pd.DataFrame):
    ws.clear()
    if df.empty:
        ws.update([COLUMNS], value_input_option="RAW")
        return
    out = df[COLUMNS].copy()
    out["hd"] = out["hd"].astype(str)
    out["jcd"] = out["jcd"].astype(str).str.zfill(2)
    out["区分"] = out["区分"].astype(str).replace("", "本線")
    out["AI的中確率(%)"] = out["AI的中確率(%)"].apply(lambda x: _to_float2(x, 0.0))
    out["直前オッズ"] = out["直前オッズ"].apply(lambda x: _to_float2(x, 0.0))
    out["期待値(EV)"] = out["期待値(EV)"].apply(lambda x: _to_float2(x, 0.0))
    out["確定済"] = out["確定済"].apply(lambda x: "TRUE" if bool(x) else "FALSE")
    out["的中"] = out["的中"].apply(lambda x: "TRUE" if bool(x) else "FALSE")
    values = [COLUMNS] + out.fillna("").values.tolist()
    ws.update(values, value_input_option="RAW")

def get_today_active_venues(hd: str) -> list[str]:
    """指定日(YYYYMMDD)に開催されている場コード一覧を取得"""
    url = f"https://www.boatrace.jp/owpc/pc/race/index?hd={hd}"
    jcds = []
    try:
        soup = fetch_soup(url)
        for a in soup.find_all("a", href=True):
            m = re.search(r"jcd=(\d{2})", a["href"])
            if m and m.group(1) in JCD_MAP and m.group(1) not in jcds:
                jcds.append(m.group(1))
        if jcds:
            return sorted(jcds)
    except Exception as e:
        print(f"  -> [get_today_active_venues] boatrace.jp fetch failed ({e}), trying B-file fallback")

    try:
        from train import get_daily_schedule_fast
        schedule = get_daily_schedule_fast(hd)
        fallback_jcds = sorted({
            str(item.get("jcd", "")).zfill(2)
            for item in schedule
            if str(item.get("jcd", "")).zfill(2) in JCD_MAP
        })
        return fallback_jcds
    except Exception as e:
        print(f"  -> [get_today_active_venues] fallback failed: {e}")
        return []


def _parse_refund_boats(soup) -> list:
    """返還になった艇（欠場・フライング・出遅れ）を探す。その艇を含む買い目は賭け金がそのまま戻る。
    ① 「返還」の見出しがある表の艇番  ② 着順の欄が F・L・K（欠場）の艇  の両方を見る"""
    boats = set()
    try:
        for cell in soup.find_all(["th", "td"]):
            if unicodedata.normalize("NFKC", cell.get_text(strip=True)) != "返還":
                continue
            table = cell.find_parent("table")
            if table is None:
                continue
            for sp in table.find_all("span", class_=re.compile(r"numberSet1_number")):
                t = unicodedata.normalize("NFKC", sp.get_text(strip=True))
                if t in {"1", "2", "3", "4", "5", "6"}:
                    boats.add(int(t))
        for tr in soup.find_all("tr"):
            tds = tr.find_all("td")
            if len(tds) < 3:
                continue
            rank = unicodedata.normalize("NFKC", tds[0].get_text(strip=True)).upper()
            if not re.fullmatch(r"(F|L|L0|L1|K|K0|K1|欠|欠場)", rank):
                continue
            boat = unicodedata.normalize("NFKC", tds[1].get_text(strip=True))
            if boat in {"1", "2", "3", "4", "5", "6"}:
                boats.add(int(boat))
    except Exception:
        pass
    return sorted(boats) if len(boats) <= 4 else []


def _settle_row(combo: str, stake: int, win_combo: str, payout_per_100: int, refund: list) -> tuple:
    """1点ぶんの (的中, 払戻金)。返還艇を含む買い目は賭け金をそのまま返す（的中には数えない）"""
    if refund and any(str(b) in combo.split("-") for b in refund):
        return False, int(stake)
    if combo == win_combo:
        return True, int(stake // 100 * payout_per_100)
    return False, 0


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
                    payout = _to_int(m_pay.group(1), 0)
                    return {"finished": True, "combo": combo, "payout": payout, "refund": _parse_refund_boats(soup)}
        return {"finished": False}
    except Exception:
        return {"finished": False}

def get_existing_prediction(hd: str, jcd: str, rno: int, df: pd.DataFrame | None = None) -> pd.DataFrame:
    if df is None:
        df = _read_all_df(_get_worksheet())
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    jcd_pad = str(jcd).zfill(2)
    sub = df[(df["hd"] == str(hd)) & (df["jcd"] == jcd_pad) & (df["rno"] == int(rno))]
    return sub.copy()

def _ensure_header(ws) -> list:
    """シートの見出しに新しい列（買い目表記・展開予想など）が無ければ右端に足す"""
    header = [str(h).strip() for h in ws.row_values(1)]
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        header = header + missing
        if ws.col_count < len(header):
            ws.add_cols(len(header) - ws.col_count)
        ws.update(range_name="A1", values=[header], value_input_option="RAW")
    return header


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
            # 上書きはシート全体の書き直しが必要になるので使わない（記録が消える危険があるため）
            return False

    header = _ensure_header(ws)
    now_str = datetime.now(JST).strftime("%Y-%m-%d %H:%M:%S")
    new_rows = []
    for _, row in picks_df.iterrows():
        category = str(row["区分"]).strip() if "区分" in row and str(row["区分"]).strip() else "本線"
        rec = {
            "記録日時": now_str,
            "hd": str(hd),
            "jcd": jcd_pad,
            "競艇場": venue_name,
            "rno": int(rno),
            "区分": category,
            "買い目": str(row["買い目"]).strip(),
            "AI的中確率(%)": _to_float2(row["AI的中確率(%)"], 0.0),
            "直前オッズ": _to_float2(row["直前オッズ"], 0.0),
            "期待値(EV)": _to_float2(row["期待値(EV)"], 0.0),
            "投資額": _to_int(row.get("投資額", bet_unit), _to_int(bet_unit, 100)),
            "確定済": "FALSE",
            "着順結果": "",
            "的中": "FALSE",
            "払戻金": 0,
            "買い目表記": str(row.get("買い目表記", "") or ""),
            "展開予想": str(row.get("展開予想", "") or ""),
            "レースタイプ": str(row.get("レースタイプ", "") or ""),
            "信頼度": str(row.get("信頼度", "") or ""),
        }
        new_rows.append([rec.get(h, "") for h in header])

    ws.append_rows(new_rows, value_input_option="RAW")
    return True

def settle_results() -> int:
    """未確定レースの結果を取得して照合する。
    旧版はシート全体を消して書き直していた（途中で失敗すると記録が消える危険があった）。
    変わった行の4列（確定済・着順結果・的中・払戻金）だけを更新する。"""
    ws = _get_worksheet()
    df = _read_all_df(ws)
    if df.empty:
        return 0

    unsettled = df[~df["確定済"]]
    if unsettled.empty:
        return 0

    header = df.attrs.get("sheet_header", COLUMNS)
    col_idx = {c: header.index(c) for c in ["確定済", "着順結果", "的中", "払戻金"] if c in header}
    targets = unsettled[["hd", "jcd", "競艇場", "rno"]].drop_duplicates(["hd", "jcd", "rno"])
    updates, result_rows = [], []
    now_str = datetime.now(JST).strftime("%Y-%m-%d %H:%M:%S")
    updated_races = 0

    for _, t in targets.iterrows():
        hd, jcd, rno = str(t["hd"]), str(t["jcd"]).zfill(2), int(t["rno"])
        res = get_race_result(hd, jcd, rno)
        if not res.get("finished"):
            continue

        win_combo = res["combo"]
        payout_per_100 = _to_int(res["payout"], 0)
        result_rows.append([hd, jcd, JCD_MAP.get(jcd, jcd), rno, win_combo, payout_per_100, now_str])

        refund = res.get("refund", [])
        if refund:
            print(f"  -> 返還あり {JCD_MAP.get(jcd, jcd)} {rno}R: {refund}号艇")
        mask = (df["hd"] == hd) & (df["jcd"] == jcd) & (df["rno"] == rno) & (~df["確定済"])
        for i in df.index[mask]:
            hit, pay = _settle_row(str(df.at[i, "買い目"]), int(df.at[i, "投資額"]), win_combo, payout_per_100, refund)
            row_no = i + 2
            vals = {"確定済": "TRUE", "着順結果": win_combo, "的中": "TRUE" if hit else "FALSE", "払戻金": pay}
            for c, v in vals.items():
                if c in col_idx:
                    updates.append({"range": f"{_col_letter(col_idx[c])}{row_no}", "values": [[v]]})
        updated_races += 1

    updates += _backfill_refunds(df, col_idx, settled_keys={(str(t["hd"]), str(t["jcd"]).zfill(2), int(t["rno"]))
                                                            for _, t in targets.iterrows()})
    if updates:
        ws.batch_update(updates, value_input_option="RAW")
    if result_rows:
        _get_worksheet(RESULTS_SHEET, RESULT_COLUMNS).append_rows(result_rows, value_input_option="RAW")
    return updated_races


REFUND_CHECK_PATH = os.path.join("racer_stats", "refund_checked.json")
REFUND_BACKFILL_PER_RUN = 2  # 予想が遅れないように1回の起動で2レースまで


def _backfill_refunds(df: pd.DataFrame, col_idx: dict, settled_keys: set) -> list:
    """返還対応の前に確定したレース（今日と昨日）を、1回の起動で数レースずつ見直す。
    返還艇を含む買い目の払戻金を賭け金に直す。見直したレースは記録して二度は見ない"""
    try:
        with open(REFUND_CHECK_PATH, encoding="utf-8") as f:
            checked = set(json.load(f))
    except Exception:
        checked = set()
    since = (datetime.now(JST) - timedelta(days=1)).strftime("%Y%m%d")
    done = df[df["確定済"] & (df["hd"].astype(str) >= since)]
    keys = done[["hd", "jcd", "rno"]].drop_duplicates().iloc[::-1]  # 新しく記録したレース（今日）から見直す
    updates, n = [], 0
    for _, k in keys.iterrows():
        key = (str(k["hd"]), str(k["jcd"]).zfill(2), int(k["rno"]))
        kid = "_".join(map(str, key))
        if kid in checked or key in settled_keys:
            checked.add(kid)
            continue
        if n >= REFUND_BACKFILL_PER_RUN:
            break
        n += 1
        res = get_race_result(*key)
        if not res.get("finished"):
            continue
        checked.add(kid)
        refund = res.get("refund", [])
        if not refund:
            continue
        print(f"  -> 返還の見直し {JCD_MAP.get(key[1], key[1])} {key[2]}R: {refund}号艇")
        mask = (df["hd"].astype(str) == key[0]) & (df["jcd"] == key[1]) & (df["rno"] == key[2])
        for i in df.index[mask]:
            hit, pay = _settle_row(str(df.at[i, "買い目"]), int(df.at[i, "投資額"]), res["combo"],
                                   _to_int(res["payout"], 0), refund)
            if "払戻金" in col_idx:
                updates.append({"range": f"{_col_letter(col_idx['払戻金'])}{i + 2}", "values": [[pay]]})
            if "的中" in col_idx:
                updates.append({"range": f"{_col_letter(col_idx['的中'])}{i + 2}", "values": [["TRUE" if hit else "FALSE"]]})
    try:
        os.makedirs(os.path.dirname(REFUND_CHECK_PATH), exist_ok=True)
        with open(REFUND_CHECK_PATH, "w", encoding="utf-8") as f:
            json.dump(sorted(checked), f)
    except Exception:
        pass
    return updates


def _aggregate_by_venue(settled_df: pd.DataFrame) -> pd.DataFrame:
    if settled_df.empty:
        return pd.DataFrame()

    race_grp = settled_df.groupby(["hd", "jcd", "競艇場", "rno"], as_index=False).agg(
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

    venue_grp["レース的中率(%)"] = (venue_grp["的中レース数"] / venue_grp["予想レース数"] * 100).apply(_to_float2)
    venue_grp["回収率(%)"] = (venue_grp["総払戻額"] / venue_grp["総投資額"] * 100).apply(_to_float2)
    venue_grp["収支(円)"] = venue_grp["総払戻額"] - venue_grp["総投資額"]
    return venue_grp.sort_values("回収率(%)", ascending=False).reset_index(drop=True)

def get_daily_venue_stats(target_hd: str, df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """指定日（当日）のみの場別成績とログを返す"""
    if df is None:
        df = _read_all_df(_get_worksheet())
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    day_df = df[df["hd"] == str(target_hd)].copy()
    if day_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    settled = day_df[day_df["確定済"]].copy()
    venue_grp = _aggregate_by_venue(settled)
    return venue_grp, day_df

def get_monthly_venue_stats(days: int = 30, df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """過去N日（デフォルト30日）の場別トータル成績と日別詳細推移を返す"""
    if df is None:
        df = _read_all_df(_get_worksheet())
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    cutoff_hd = (datetime.now(JST) - timedelta(days=days)).strftime("%Y%m%d")
    sub = df[(df["hd"] >= cutoff_hd) & (df["確定済"])].copy()
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()

    venue_grp = _aggregate_by_venue(sub)

    race_grp = sub.groupby(["hd", "jcd", "競艇場", "rno"], as_index=False).agg(
        点数=("買い目", "count"),
        投資額=("投資額", "sum"),
        払戻額=("払戻金", "sum"),
        的中=("的中", "any")
    )

    daily_grp = race_grp.groupby(["hd", "jcd", "競艇場"], as_index=False).agg(
        予想レース数=("rno", "count"),
        購入総点数=("点数", "sum"),
        的中レース数=("的中", "sum"),
        総投資額=("投資額", "sum"),
        総払戻額=("払戻額", "sum")
    )
    daily_grp["レース的中率(%)"] = (daily_grp["的中レース数"] / daily_grp["予想レース数"] * 100).apply(_to_float2)
    daily_grp["回収率(%)"] = (daily_grp["総払戻額"] / daily_grp["総投資額"] * 100).apply(_to_float2)
    daily_grp["収支(円)"] = daily_grp["総払戻額"] - daily_grp["総投資額"]
    daily_grp = daily_grp.sort_values(["hd", "jcd"], ascending=[False, True]).reset_index(drop=True)

    return venue_grp, daily_grp

def get_venue_stats() -> tuple[pd.DataFrame, pd.DataFrame]:
    ws = _get_worksheet()
    df = _read_all_df(ws)
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    settled = df[df["確定済"]].copy()
    if settled.empty:
        return pd.DataFrame(), df

    return _aggregate_by_venue(settled), df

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
            payout = f"{_to_int(res.get('payout', 0), 0):,}円" if res.get("finished") else "-"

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