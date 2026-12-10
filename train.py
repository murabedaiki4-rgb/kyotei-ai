import os
import re
import time
import struct
import pickle
import argparse
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np
from scraper import JCD_MAP

DATA_CSV = "race_history.csv"
CACHE_DIR = "history_cache"          # 日別のパース結果キャッシュ（再ダウンロード不要にする）
MODEL_PKL = "kyotei_lgb_model.pkl"
MODEL_VERSION = 2                    # 旧モデル(v1)とは特徴量が違うので再学習が必要
GRADE_MAP = {"A1": 4, "A2": 3, "B1": 2, "B2": 1}

# ------------------------------------------------------------------
# 特徴量
#   【重要】学習データ（B/Kファイル）と予想時（公式サイト）の両方で
#   「レース前に」同じ意味で取れる値だけを使う。
#   - 旧版の 平均ST / 展示ST / ST_レース内差 は、学習時にKファイルの
#     「本番のスタートタイミング」が入っていた（＝レース結果の一部）ため削除。
#   - チルトは学習データに存在しない（常に0）ため削除。
# ------------------------------------------------------------------
BASE_COLS = [
    "枠番", "展示進入", "jcd", "級別数値", "全国勝率", "全国2連率", "当地勝率",
    "モーター2連率", "展示タイム", "風速", "波高",
]
LEGACY_FEATURE_COLS = BASE_COLS + [
    "勝率_レース内差", "当地勝率_レース内差", "モーター_レース内差",
    "展示タイム_レース内差", "展示タイム順位", "勝率順位", "進入変化",
]
# 選手の過去の傾向（そのレースより前の成績だけで計算。学習と予想で同じ定義）
RACER_COLS = [
    "平均ST_個人", "ST安定度", "コース1着率_個人", "コース3連対率_個人",
    "まくり勝率_個人", "差し勝率_個人", "平均ST_レース内差", "内側とのST差",
]
FEATURE_COLS = LEGACY_FEATURE_COLS + RACER_COLS

RACER_ST_WINDOW = 30          # 平均STは直近30走（フライングは除く）
RACER_SHRINK = 10             # 出走が少ない選手は全体の平均に寄せる強さ（出走10回分）
COURSE_BASE_W1 = {1: 0.55, 2: 0.14, 3: 0.12, 4: 0.10, 5: 0.06, 6: 0.03}
COURSE_BASE_TOP3 = {1: 0.80, 2: 0.55, 3: 0.50, 4: 0.45, 5: 0.35, 6: 0.22}
BASE_MAKURI, BASE_SASHI = 0.05, 0.03   # 2〜6コースからの出走のうち、まくり(まくり差し含む)/差しで勝つ割合
DEFAULT_ST, DEFAULT_ST_STD = 0.16, 0.05


def _shrink(k_success, n, base):
    return (k_success + RACER_SHRINK * base) / (n + RACER_SHRINK)


def add_racer_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """学習・検証用: 各行（1艇）に、その選手の「このレースより前」の傾向を付ける。
    同じ日の後のレースや未来のレースの結果は一切使わない"""
    df = df.copy()
    if "本番ST" not in df.columns or "決まり手" not in df.columns:
        raise RuntimeError("race_history.csv に本番ST・決まり手がありません。データを取り直してください。")
    df["_ord"] = np.arange(len(df))
    df = df.sort_values(["登録番号", "hd", "rno"], kind="mergesort")
    c = pd.to_numeric(df["展示進入"], errors="coerce").fillna(df["枠番"]).astype(int)
    won = (df["着順"] == 1)
    km = df["決まり手"].fillna("").astype(str)
    st_ok = df["本番ST"].where(df["フライング"] == 0)

    reg = df["登録番号"]
    # スタート: 直近30走の平均とばらつき（今回のレースは含めない）
    prev_st = st_ok.groupby(reg).shift(1)
    df["平均ST_個人"] = prev_st.groupby(reg).transform(lambda x: x.rolling(RACER_ST_WINDOW, min_periods=3).mean())
    df["ST安定度"] = prev_st.groupby(reg).transform(lambda x: x.rolling(RACER_ST_WINDOW, min_periods=5).std())

    # 今回のコースでの成績（これまでの通算）
    key = [reg, c]
    n_c = df.groupby(key).cumcount()
    w1_c = won.astype(int).groupby(key).cumsum() - won.astype(int)
    t3 = (df["着順"] <= 3).astype(int)
    t3_c = t3.groupby(key).cumsum() - t3
    df["コース1着率_個人"] = _shrink(w1_c, n_c, c.map(COURSE_BASE_W1))
    df["コース3連対率_個人"] = _shrink(t3_c, n_c, c.map(COURSE_BASE_TOP3))

    # 決まり手の傾向（2〜6コースから出たときに、まくり/差しで勝つ割合。これまでの通算）
    outer = (c >= 2).astype(int)
    mk = (won & (c >= 2) & km.isin(["まくり", "まくり差し"])).astype(int)
    ss = (won & (c >= 2) & (km == "差し")).astype(int)
    n_o = outer.groupby(reg).cumsum() - outer
    df["まくり勝率_個人"] = _shrink(mk.groupby(reg).cumsum() - mk, n_o, BASE_MAKURI)
    df["差し勝率_個人"] = _shrink(ss.groupby(reg).cumsum() - ss, n_o, BASE_SASHI)

    df = df.sort_values("_ord").drop(columns="_ord")
    df["平均ST_個人"] = df["平均ST_個人"].fillna(DEFAULT_ST)
    df["ST安定度"] = df["ST安定度"].fillna(DEFAULT_ST_STD)
    return df


def build_racer_profiles(hist: pd.DataFrame) -> dict:
    """予想用: 過去の結果から選手ごとの傾向をまとめる（add_racer_history_features と同じ定義）"""
    hist = hist.sort_values(["hd", "rno"], kind="mergesort")
    c = pd.to_numeric(hist["展示進入"], errors="coerce").fillna(hist["枠番"]).astype(int)
    hist = hist.assign(_c=c, _won=(hist["着順"] == 1), _t3=(hist["着順"] <= 3),
                       _km=hist["決まり手"].fillna("").astype(str))
    prof = {}
    for reg, g in hist.groupby("登録番号", sort=False):
        last = g.tail(RACER_ST_WINDOW)               # 学習と同じく「直近30走」からフライングを除く
        st = last.loc[last["フライング"] == 0, "本番ST"]
        course = {}
        for cc, gc in g.groupby("_c"):
            course[int(cc)] = [int(len(gc)), int(gc["_won"].sum()), int(gc["_t3"].sum())]
        o = g[g["_c"] >= 2]
        prof[str(reg)] = {
            "st_mean": float(st.mean()) if len(st) >= 3 else None,
            "st_std": float(st.std()) if len(st) >= 5 else None,
            "course": course,
            "outer_n": int(len(o)),
            "makuri": int((o["_won"] & o["_km"].isin(["まくり", "まくり差し"])).sum()),
            "sashi": int((o["_won"] & (o["_km"] == "差し")).sum()),
        }
    return prof


def apply_racer_profiles(df: pd.DataFrame, profiles: dict | None) -> pd.DataFrame:
    """予想用: 1レース分のDataFrame（登録番号・展示進入あり）に選手の傾向の列を付ける"""
    df = df.copy()
    rows = []
    for _, r in df.iterrows():
        p = (profiles or {}).get(str(r.get("登録番号", "")), {})
        c = int(r["展示進入"]) if pd.notna(r.get("展示進入")) else int(r["枠番"])
        n, w1, t3 = (p.get("course", {}).get(c) or p.get("course", {}).get(str(c)) or [0, 0, 0])
        no = p.get("outer_n", 0)
        rows.append({
            "平均ST_個人": p.get("st_mean") if p.get("st_mean") is not None else DEFAULT_ST,
            "ST安定度": p.get("st_std") if p.get("st_std") is not None else DEFAULT_ST_STD,
            "コース1着率_個人": _shrink(w1, n, COURSE_BASE_W1.get(c, 0.1)),
            "コース3連対率_個人": _shrink(t3, n, COURSE_BASE_TOP3.get(c, 0.4)),
            "まくり勝率_個人": _shrink(p.get("makuri", 0), no, BASE_MAKURI),
            "差し勝率_個人": _shrink(p.get("sashi", 0), no, BASE_SASHI),
        })
    extra = pd.DataFrame(rows, index=df.index)
    for col in extra.columns:
        df[col] = extra[col].astype(float)
    return df


def add_race_features(df: pd.DataFrame, group_col: str | None = None) -> pd.DataFrame:
    """レース内の相対特徴量を付与（学習・予測で完全に同じ処理を通す）"""
    df = df.copy()
    g = df.groupby(group_col, sort=False) if group_col else None

    def _diff(col):
        mean = g[col].transform("mean") if g is not None else df[col].mean()
        return (df[col] - mean).astype(float)

    def _rank(col, ascending):
        if g is not None:
            return g[col].rank(ascending=ascending, method="min").astype(float)
        return df[col].rank(ascending=ascending, method="min").astype(float)

    df["勝率_レース内差"] = _diff("全国勝率")
    df["当地勝率_レース内差"] = _diff("当地勝率")
    df["モーター_レース内差"] = _diff("モーター2連率")
    df["展示タイム_レース内差"] = _diff("展示タイム")
    df["展示タイム順位"] = _rank("展示タイム", True)
    df["勝率順位"] = _rank("全国勝率", False)
    df["進入変化"] = (df["展示進入"] - df["枠番"]).astype(float)
    if "平均ST_個人" in df.columns:
        df["平均ST_レース内差"] = _diff("平均ST_個人")
        # 内側（1つ内のコース）の艇と比べて、平均STがどれだけ速いか（＋なら自分が速い＝まくりやすい）
        key = df[group_col].astype(str) if group_col else pd.Series("r", index=df.index)
        cpos = pd.to_numeric(df["展示進入"], errors="coerce")
        lut = dict(zip(zip(key, cpos), df["平均ST_個人"]))
        inner = [lut.get((k, cc - 1)) for k, cc in zip(key, cpos)]
        df["内側とのST差"] = [float(i - s_) if i is not None and pd.notna(i) else 0.0
                           for i, s_ in zip(inner, df["平均ST_個人"])]
    return df


def build_features(df_boats: pd.DataFrame, before_info: dict, jcd: str, profiles: dict | None = None) -> pd.DataFrame:
    """予想時：1レース分（最大6艇）の特徴量DataFrameを生成"""
    ex_df = pd.DataFrame.from_dict(before_info["ex_data"], orient="index").reset_index().rename(columns={"index": "枠番"})
    df = pd.merge(df_boats, ex_df, on="枠番", how="left")

    df["jcd"] = int(jcd)
    df["級別数値"] = pd.to_numeric(df["級別"].map(GRADE_MAP), errors="coerce").fillna(2).astype(float)
    df["風速"] = pd.to_numeric(before_info.get("wind_speed", 2), errors="coerce")
    df["波高"] = pd.to_numeric(before_info.get("wave_height", 2), errors="coerce")

    for col in BASE_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        else:
            df[col] = np.nan

    df["展示タイム"] = df["展示タイム"].fillna(df["展示タイム"].mean()).fillna(6.80)
    df["展示進入"] = df["展示進入"].fillna(df["枠番"])
    df = apply_racer_profiles(df, profiles)

    df = add_race_features(df)
    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)
    df["枠番"] = df["枠番"].astype(int)
    df["jcd"] = df["jcd"].astype(int)
    return df


# ------------------------------------------------------------------
# スコア → 3連単確率（Plackett-Luce / 温度付きハーヴィル）
#   P(i-j-k) = softmax(a1*s)_i × softmax_{残り}(a2*s)_j × softmax_{残り}(a3*s)_k
#   a1,a2,a3 は検証データの「実際の3連単結果」に対する対数尤度が最大になるよう学習。
#   2着・3着は1着ほど実力通りに決まらないので、通常 a2,a3 < a1 になる。
# ------------------------------------------------------------------
def trifecta_probs_from_scores(boats: list, scores, temps) -> tuple[dict, dict]:
    s = np.asarray(scores, dtype=float)
    s = s - s.max()
    a1, a2, a3 = temps
    e1, e2, e3 = np.exp(a1 * s), np.exp(a2 * s), np.exp(a3 * s)
    t1, t2, t3 = e1.sum(), e2.sum(), e3.sum()
    n = len(boats)
    probs = {}
    for i in range(n):
        p1 = e1[i] / t1
        d2 = t2 - e2[i]
        for j in range(n):
            if j == i:
                continue
            p2 = e2[j] / d2
            d3 = t3 - e3[i] - e3[j]
            for k in range(n):
                if k == i or k == j:
                    continue
                probs[f"{int(boats[i])}-{int(boats[j])}-{int(boats[k])}"] = p1 * p2 * e3[k] / d3
    win = {int(b): float(e1[i] / t1) for i, b in enumerate(boats)}
    return probs, win


def _stage_loglik(a: float, S: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    z = np.where(mask, a * S, -np.inf)
    m = z.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(z - m).sum(axis=1))
    return float((a * S[np.arange(len(S)), target] - lse).sum())


def fit_temperatures(S: np.ndarray, firsts: np.ndarray, seconds: np.ndarray, thirds: np.ndarray) -> tuple:
    """各着順の温度を1次元探索で最尤推定（3段は独立に分解できる）"""
    R, n = S.shape
    rows = np.arange(R)
    full = np.ones((R, n), dtype=bool)
    m2 = full.copy(); m2[rows, firsts] = False
    m3 = m2.copy(); m3[rows, seconds] = False

    temps = []
    for target, mask in [(firsts, full), (seconds, m2), (thirds, m3)]:
        grid = np.exp(np.linspace(np.log(0.01), np.log(20.0), 120))
        lls = [_stage_loglik(a, S, target, mask) for a in grid]
        best = grid[int(np.argmax(lls))]
        fine = np.linspace(best * 0.85, best * 1.15, 61)
        lls = [_stage_loglik(a, S, target, mask) for a in fine]
        temps.append(float(fine[int(np.argmax(lls))]))
    return tuple(temps)


def get_active_jcds(hd: str) -> list:
    """指定日に開催している競艇場コード一覧を取得（app.py用）"""
    from scraper import fetch_soup
    url = f"https://www.boatrace.jp/owpc/pc/race/index?hd={hd}"
    soup = fetch_soup(url)
    jcds = set()
    for a in soup.select("a[href*='jcd=']"):
        m = re.search(r"jcd=(\d{2})", a["href"])
        if m and m.group(1) in JCD_MAP:
            jcds.add(m.group(1))
    return sorted(list(jcds))

def get_daily_schedule_fast(hd: str) -> list:
    """公式Bファイル(番組表LZH)1本から全開催場・全レースの締切時刻を0.5秒で一括取得"""
    ym = hd[:6]
    ymd_short = hd[2:]
    url_b = f"https://www1.mbrace.or.jp/od2/B/{ym}/b{ymd_short}.lzh"
    text = download_lzh_text(url_b)
    if not text:
        return []

    schedule = []
    current_jcd = None
    zen2han = str.maketrans("０１２３４５６７８９：Ｒ", "0123456789:R")

    for line in text.splitlines():
        norm = line.translate(zen2han)
        bgn_m = re.match(r"^(\d{2})BBGN", norm.strip())
        if bgn_m and bgn_m.group(1) in JCD_MAP:
            current_jcd = bgn_m.group(1)
            continue

        r_m = re.search(r"^\s*(\d{1,2})R\s+.*?電話投票締切予定(\d{2}:\d{2})", norm)
        if r_m and current_jcd:
            schedule.append({
                "hd": hd,
                "jcd": current_jcd,
                "場名": JCD_MAP[current_jcd],
                "R": int(r_m.group(1)),
                "締切時刻": r_m.group(2)
            })

    schedule.sort(key=lambda x: (x["締切時刻"], x["jcd"], x["R"]))
    return schedule

# --- Pure Python LZH (-lh5-) 解凍デコーダ ---
def _decode_lh5(comp_data: bytes, orig_size: int) -> bytes:
    UCHAR_MAX = 255
    DICBIT = 13
    DICSIZ = 1 << DICBIT
    MAXMATCH = 256
    THRESHOLD = 3
    NC = UCHAR_MAX + MAXMATCH + 2 - THRESHOLD
    CBIT = 9
    CODE_BIT = 16
    NP = DICBIT + 1
    NT = CODE_BIT + 3
    PBIT = 4
    TBIT = 5
    NPT = max(NT, NP)

    bitbuf = 0
    subbitbuf = 0
    bitcount = 0
    pos = 0
    data_len = len(comp_data)

    def fillbuf(n):
        nonlocal bitbuf, subbitbuf, bitcount, pos
        bitbuf = (bitbuf << n) & 0xFFFF
        while n > bitcount:
            n -= bitcount
            bitbuf |= (subbitbuf << n) & 0xFFFF
            if pos < data_len:
                subbitbuf = comp_data[pos]
                pos += 1
            else:
                subbitbuf = 0
            bitcount = 8
        bitcount -= n
        bitbuf |= (subbitbuf >> bitcount) & 0xFFFF

    def getbits(n):
        x = bitbuf >> (16 - n)
        fillbuf(n)
        return x

    def make_table(nchar, bitlen, tablebits, table):
        count = [0] * 17
        weight = [0] * 17
        start = [0] * 18
        for i in range(nchar):
            count[bitlen[i]] += 1
        start[1] = 0
        for i in range(1, 17):
            start[i + 1] = start[i] + (count[i] << (16 - i))
        jutbits = 16 - tablebits
        for i in range(1, tablebits + 1):
            start[i] >>= jutbits
            weight[i] = 1 << (tablebits - i)
        for i in range(tablebits + 1, 17):
            weight[i] = 1 << (16 - i)
        i = start[tablebits + 1] >> jutbits
        if i != 0:
            k = 1 << tablebits
            while i != k:
                table[i] = 0
                i += 1
        avail = nchar
        left = [0] * (2 * NC - 1)
        right = [0] * (2 * NC - 1)
        for ch in range(nchar):
            l = bitlen[ch]
            if l == 0:
                continue
            nextcode = start[l] + weight[l]
            if l <= tablebits:
                for k in range(start[l], nextcode):
                    table[k] = ch
            else:
                k = start[l]
                p_idx = k >> jutbits
                is_right = False
                cur_node = p_idx
                i_shift = l - tablebits
                k <<= tablebits
                for _ in range(i_shift):
                    if cur_node == p_idx:
                        if table[p_idx] == 0:
                            left[avail] = right[avail] = 0
                            table[p_idx] = avail
                            avail += 1
                        cur_node = table[p_idx]
                    else:
                        if is_right:
                            if right[cur_node] == 0:
                                left[avail] = right[avail] = 0
                                right[cur_node] = avail
                                avail += 1
                            cur_node = right[cur_node]
                        else:
                            if left[cur_node] == 0:
                                left[avail] = right[avail] = 0
                                left[cur_node] = avail
                                avail += 1
                            cur_node = left[cur_node]
                    is_right = bool(k & 0x8000)
                    k = (k << 1) & 0xFFFF
                if is_right:
                    right[cur_node] = ch
                else:
                    left[cur_node] = ch
            start[l] = nextcode
        return left, right

    pt_len = [0] * NPT
    pt_table = [0] * 256
    c_len = [0] * NC
    c_table = [0] * 4096
    pt_left = pt_right = c_left = c_right = []

    def read_pt_len(nn, nbit, i_special):
        nonlocal pt_left, pt_right
        n = getbits(nbit)
        if n == 0:
            c = getbits(nbit)
            for i in range(nn):
                pt_len[i] = 0
            for i in range(256):
                pt_table[i] = c
        else:
            i = 0
            while i < n:
                c = bitbuf >> 13
                if c == 7:
                    mask = 1 << 12
                    while mask & bitbuf:
                        mask >>= 1
                        c += 1
                fillbuf(3 if c < 7 else c - 3)
                pt_len[i] = c
                i += 1
                if i == i_special:
                    c = getbits(2)
                    for _ in range(c):
                        pt_len[i] = 0
                        i += 1
            while i < nn:
                pt_len[i] = 0
                i += 1
            pt_left, pt_right = make_table(nn, pt_len, 8, pt_table)

    def read_c_len():
        nonlocal c_left, c_right
        n = getbits(CBIT)
        if n == 0:
            c = getbits(CBIT)
            for i in range(NC):
                c_len[i] = 0
            for i in range(4096):
                c_table[i] = c
        else:
            i = 0
            while i < n:
                c = pt_table[bitbuf >> 8]
                if c >= NT:
                    mask = 1 << 7
                    while True:
                        c = pt_right[c] if (bitbuf & mask) else pt_left[c]
                        mask >>= 1
                        if c < NT:
                            break
                fillbuf(pt_len[c])
                if c <= 2:
                    if c == 0:
                        c = 1
                    elif c == 1:
                        c = getbits(4) + 3
                    else:
                        c = getbits(CBIT) + 20
                    for _ in range(c):
                        c_len[i] = 0
                        i += 1
                else:
                    c_len[i] = c - 2
                    i += 1
            while i < NC:
                c_len[i] = 0
                i += 1
            c_left, c_right = make_table(NC, c_len, 12, c_table)

    def decode_c():
        j = c_table[bitbuf >> 4]
        if j >= NC:
            mask = 1 << 3
            while True:
                j = c_right[j] if (bitbuf & mask) else c_left[j]
                mask >>= 1
                if j < NC:
                    break
        fillbuf(c_len[j])
        return j

    def decode_p():
        j = pt_table[bitbuf >> 8]
        if j >= NP:
            mask = 1 << 7
            while True:
                j = pt_right[j] if (bitbuf & mask) else pt_left[j]
                mask >>= 1
                if j < NP:
                    break
        fillbuf(pt_len[j])
        if j != 0:
            j = (1 << (j - 1)) + getbits(j - 1)
        return j

    fillbuf(16)
    out = bytearray()
    dicsiz_buf = bytearray(DICSIZ)
    r = 0
    blocksize = 0

    while len(out) < orig_size:
        if blocksize == 0:
            blocksize = getbits(16)
            read_pt_len(NT, TBIT, 3)
            read_c_len()
            read_pt_len(NP, PBIT, -1)
        blocksize -= 1
        c = decode_c()
        if c <= UCHAR_MAX:
            dicsiz_buf[r] = c
            out.append(c)
            r = (r + 1) & (DICSIZ - 1)
        else:
            j = c - (UCHAR_MAX + 1 - THRESHOLD)
            i = (r - decode_p() - 1) & (DICSIZ - 1)
            for _ in range(j):
                ch = dicsiz_buf[i]
                dicsiz_buf[r] = ch
                out.append(ch)
                r = (r + 1) & (DICSIZ - 1)
                i = (i + 1) & (DICSIZ - 1)
                if len(out) >= orig_size:
                    break
    return bytes(out)

def download_lzh_text(url: str) -> str:
    """公式LZHファイルをダウンロードしPure Pythonで展開してShift-JIS文字列を返す"""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "*/*",
    }
    try:
        res = requests.get(url, headers=headers, timeout=15)
    except Exception as e:
        print(f"[download_lzh_text] request error url={url}: {e}")
        return ""

    if res.status_code != 200:
        print(f"[download_lzh_text] non-200 status={res.status_code} url={url}")
        return ""

    buf = res.content
    idx = 0
    texts = []
    while idx < len(buf) - 21:
        hdr_size = buf[idx]
        if hdr_size == 0:
            break
        method = buf[idx + 2:idx + 7].decode("ascii", errors="ignore")
        comp_size, orig_size = struct.unpack("<II", buf[idx + 7:idx + 15])
        level = buf[idx + 20]
        if level == 0 or level == 1:
            data_start = idx + hdr_size + 2
        elif level == 2:
            total_hdr = struct.unpack("<H", buf[idx:idx + 2])[0]
            data_start = idx + total_hdr
        else:
            break
        comp_data = buf[data_start:data_start + comp_size]
        if method == "-lh5-":
            raw = _decode_lh5(comp_data, orig_size)
            texts.append(raw.decode("cp932", errors="ignore"))
        elif method == "-lh0-":
            texts.append(comp_data.decode("cp932", errors="ignore"))
        idx = data_start + comp_size

    joined = "\n".join(texts)
    if not joined:
        print(f"[download_lzh_text] empty extracted text len(buf)={len(buf)} url={url}")
    return joined


def parse_b_file(text: str, hd: str) -> dict:
    """番組表ファイル(Bファイル)から全場・全レースの選手級別・勝率・モーター2連率を抽出"""
    b_map = {}
    current_jcd = None
    current_rno = None
    jcd_rev = {v: k for k, v in JCD_MAP.items()}
    zen2han = str.maketrans("０１２３４５６７８９Ｒ", "0123456789R")

    for line in text.splitlines():
        norm_line = line.translate(zen2han)

        bgn_m = re.match(r"^(\d{2})BBGN", norm_line.strip())
        if bgn_m and bgn_m.group(1) in JCD_MAP:
            current_jcd = bgn_m.group(1)
            continue

        if "月" in norm_line and "日" in norm_line:
            clean_line = norm_line.replace(" ", "").replace("　", "")
            for name, code in jcd_rev.items():
                if name in clean_line:
                    current_jcd = code
                    break

        r_match = re.match(r"^\s*(\d{1,2})R\s+", norm_line)
        if r_match and current_jcd:
            current_rno = int(r_match.group(1))
            continue

        m = re.match(
            r"^\s*([1-6])\s+(\d{4}).+?([AB][12])\s+(\d+\.\d{2})\s+(\d+\.\d{2})\s+(\d+\.\d{2})\s+\d+\.\d{2}\s+\d+\s+(\d+\.\d{2})",
            norm_line
        )
        if m and current_jcd and current_rno:
            boat_no = int(m.group(1))
            b_map[(hd, int(current_jcd), current_rno, boat_no)] = {
                "級別数値": GRADE_MAP.get(m.group(3), 2),
                "全国勝率": float(m.group(4)),
                "全国2連率": float(m.group(5)),
                "当地勝率": float(m.group(6)),
                "モーター2連率": float(m.group(7)),
            }
    return b_map


def _parse_k_race_header(line: str) -> tuple[int, int]:
    """Kファイルのレース見出し行から風速(m)・波高(cm)を取得。
    旧版は最初の「数字+m」を拾っていたため、距離「H1800m」を風速と誤認していた。"""
    ws = re.search(r"風[^\d]*?(\d+)\s*m", line)
    wh = re.search(r"波[^\d]*?(\d+)\s*cm", line)
    return (int(ws.group(1)) if ws else 0, int(wh.group(1)) if wh else 0)


def parse_k_file(text: str, hd: str, b_map: dict) -> list:
    """競走結果ファイル(Kファイル)と番組表(b_map)を結合して学習データを生成"""
    rows = []
    current_jcd = None
    current_rno = None
    wind_speed = 0
    wave_height = 0
    race_boats = []
    kimarite = ""

    jcd_rev = {v: k for k, v in JCD_MAP.items()}

    for line in text.splitlines():
        bgn_m = re.match(r"^(\d{2})KBGN", line.strip())
        if bgn_m and bgn_m.group(1) in JCD_MAP:
            current_jcd = bgn_m.group(1)
            continue

        if "［成績］" in line:
            clean_head = line.split("［成績］")[0].replace(" ", "").replace("　", "")
            for name, code in jcd_rev.items():
                if name in clean_head:
                    current_jcd = code
                    break

        r_match = re.match(r"^\s*(\d{1,2})R\s+", line)
        if r_match and current_jcd:
            if len(race_boats) == 6:
                rows.extend(_finalize_race(race_boats, hd, current_jcd, current_rno, wind_speed, wave_height, b_map, kimarite))
            current_rno = int(r_match.group(1))
            race_boats = []
            kimarite = ""
            wind_speed, wave_height = _parse_k_race_header(line)
            continue

        # 決まり手は各レースの見出し行（「着 艇 登番 … ﾚｰｽﾀｲﾑ 逃げ」）の末尾にある
        if "ﾚｰｽﾀｲﾑ" in line and current_rno:
            km = re.search(r"ﾚｰｽﾀｲﾑ\s*(\S+)", line)
            kimarite = km.group(1).strip("　 ") if km else ""
            continue

        m = re.match(
            r"^\s*(0[1-6]|[A-Z0-9一-鿿]{1,2})\s+([1-6])\s+(\d{4})\s+.+?\s+\d+\s+\d+\s+(\d+\.\d{2})\s+([1-6])\s+(F?\d*\.\d{2})",
            line
        )
        if m and current_jcd and current_rno:
            rank_str = m.group(1)
            rank = int(rank_str) if rank_str.startswith("0") else 6   # F/L/K/S/転/落 等は着外扱い
            race_boats.append({
                "枠番": int(m.group(2)),
                "登録番号": m.group(3),
                "着順": rank,
                "展示タイム": float(m.group(4)),
                # 注意: Kファイルの進入は「本番の進入コース」。展示進入とほぼ一致するので代用している。
                "展示進入": int(m.group(5)),
                # 本番のスタートタイミング。このレースの特徴量には使わない（結果そのもの）。
                # 選手の「過去のスタート傾向」を作るためだけに保存する
                "本番ST": float(m.group(6).replace("F", "")),
                "フライング": 1 if m.group(6).startswith("F") else 0,
            })

    if len(race_boats) == 6 and current_jcd and current_rno:
        rows.extend(_finalize_race(race_boats, hd, current_jcd, current_rno, wind_speed, wave_height, b_map, kimarite))

    return rows


def _finalize_race(boats: list, hd: str, jcd: str, rno: int, wind: int, wave: int, b_map: dict,
                   kimarite: str = "") -> list:
    df = pd.DataFrame(boats).sort_values("枠番").reset_index(drop=True)
    if len(df) != 6:
        return []

    jcd_int = int(jcd)
    infos = [b_map.get((hd, jcd_int, rno, int(b))) for b in df["枠番"]]
    if any(info is None for info in infos):
        return []

    for key in ["級別数値", "全国勝率", "全国2連率", "当地勝率", "モーター2連率"]:
        df[key] = [info[key] for info in infos]
    df["hd"] = hd
    df["jcd"] = jcd_int
    df["rno"] = rno
    df["風速"] = wind
    df["波高"] = wave
    df["決まり手"] = kimarite  # レースの決まり手（1着艇の勝ち方）。選手の傾向づくり専用
    return df.to_dict("records")


def load_day(dt: datetime) -> pd.DataFrame:
    """1日分の学習データを取得（history_cache/ にキャッシュ）"""
    os.makedirs(CACHE_DIR, exist_ok=True)
    hd = dt.strftime("%Y%m%d")
    cache_path = os.path.join(CACHE_DIR, f"{hd}.csv")
    if os.path.exists(cache_path):
        cached = pd.read_csv(cache_path, dtype={"hd": str, "登録番号": str})
        # 旧版のキャッシュ（決まり手・本番STなし）は取り直す
        if "決まり手" in cached.columns and "本番ST" in cached.columns:
            return cached

    ym = dt.strftime("%Y%m")
    ymd_short = dt.strftime("%y%m%d")
    url_k = f"https://www1.mbrace.or.jp/od2/K/{ym}/k{ymd_short}.lzh"
    url_b = f"https://www1.mbrace.or.jp/od2/B/{ym}/b{ymd_short}.lzh"
    time.sleep(0.3)
    txt_b = download_lzh_text(url_b)
    txt_k = download_lzh_text(url_k)
    if not (txt_b and txt_k):
        return pd.DataFrame()
    rows = parse_k_file(txt_k, hd, parse_b_file(txt_b, hd))
    day_df = pd.DataFrame(rows)
    if not day_df.empty:
        day_df.to_csv(cache_path, index=False, encoding="utf-8-sig")
    return day_df


def collect_bulk_history(days_back: int = 365):
    """公式Kファイル（結果）とBファイル（番組表）から学習データを構築"""
    frames = []
    today = datetime.now()
    for d in range(1, days_back + 1):
        dt = today - timedelta(days=d)
        try:
            day_df = load_day(dt)
            if not day_df.empty:
                frames.append(day_df)
                print(f"{dt:%Y%m%d}: {len(day_df)//6} レース")
        except Exception as e:
            print(f"{dt:%Y%m%d}: スキップ ({e})")

    if frames:
        df = pd.concat(frames, ignore_index=True)
        df.to_csv(DATA_CSV, index=False, encoding="utf-8-sig")
        print(f"\n合計 {len(df)//6} レースを {DATA_CSV} に保存しました")
        # 風速が距離を拾っていないか確認（旧版のバグ再発チェック）
        if df["風速"].max() > 30:
            print("⚠️ 風速に30m超の値があります。Kファイルのパースを確認してください。")


def _prepare_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hd"] = df["hd"].astype(str)
    df["jcd"] = df["jcd"].astype(int)
    df["race_id"] = df["hd"] + "_" + df["jcd"].astype(str).str.zfill(2) + "_" + df["rno"].astype(int).astype(str).str.zfill(2)
    df = df.sort_values(["hd", "jcd", "rno", "枠番"]).reset_index(drop=True)
    df = df[df.groupby("race_id")["枠番"].transform("count") == 6].reset_index(drop=True)
    df = add_race_features(df, "race_id")
    for col in FEATURE_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)
    df["jcd"] = df["jcd"].astype(int)
    df["label"] = df["着順"].map({1: 3, 2: 2, 3: 1}).fillna(0).astype(int)
    return df


def _race_matrices(part: pd.DataFrame, scores: np.ndarray):
    """6艇×レースの行列に変換し、1-2-3着が揃っているレースだけ返す"""
    S = scores.reshape(-1, 6)
    ranks = part["着順"].to_numpy().reshape(-1, 6)
    ok = ((ranks == 1).sum(1) == 1) & ((ranks == 2).sum(1) == 1) & ((ranks == 3).sum(1) == 1)
    ranks = ranks[ok]
    return S[ok], (ranks == 1).argmax(1), (ranks == 2).argmax(1), (ranks == 3).argmax(1)


def evaluate(S, f, s, t, temps) -> dict:
    R = len(S)
    rows = np.arange(R)
    ll = 0.0
    full = np.ones_like(S, dtype=bool)
    m2 = full.copy(); m2[rows, f] = False
    m3 = m2.copy(); m3[rows, s] = False
    for a, target, mask in zip(temps, [f, s, t], [full, m2, m3]):
        ll += _stage_loglik(a, S, target, mask)
    top1_hit, top10_hit = 0, 0
    for r in range(R):
        probs, _ = trifecta_probs_from_scores(list(range(6)), S[r], temps)
        ranked = sorted(probs.items(), key=lambda kv: -kv[1])
        actual = f"{f[r]}-{s[r]}-{t[r]}"
        top1_hit += ranked[0][0] == actual
        top10_hit += actual in {c for c, _ in ranked[:10]}
    return {
        "races": int(R),
        "1着的中率": float((S.argmax(1) == f).mean()),
        "1号艇1着率(参考)": float((f == 0).mean()),
        "3連単logloss": float(-ll / R),
        "3連単logloss(ランダム)": float(np.log(120)),
        "3連単1点目的中率": top1_hit / R,
        "3連単上位10点カバー率": top10_hit / R,
    }


def _top3_targets(part: pd.DataFrame):
    ranks = part["着順"].to_numpy().reshape(-1, 6)
    return (ranks == 1).argmax(1), (ranks == 2).argmax(1), (ranks == 3).argmax(1)


def pl_top3_objective(preds: np.ndarray, targets) -> tuple:
    """1着→2着→3着の順に選ばれる確率（Plackett-Luce）の対数尤度を直接最大化する勾配。
    予想時に使う3連単確率と同じ式をそのまま学習する。"""
    S = preds.reshape(-1, 6)
    R = len(S)
    rows = np.arange(R)
    grad = np.zeros_like(S)
    hess = np.zeros_like(S)
    mask = np.ones_like(S, dtype=bool)
    for tgt in targets:
        z = np.where(mask, S, -np.inf)
        z = z - z.max(axis=1, keepdims=True)
        e = np.where(mask, np.exp(z), 0.0)
        p = e / e.sum(axis=1, keepdims=True)
        grad += p
        grad[rows, tgt] -= 1.0
        hess += p * (1.0 - p)
        mask[rows, tgt] = False
    return grad.ravel(), np.maximum(hess.ravel(), 1e-6)


def pl_top3_logloss(preds: np.ndarray, targets) -> float:
    S = preds.reshape(-1, 6)
    R = len(S)
    rows = np.arange(R)
    mask = np.ones_like(S, dtype=bool)
    ll = 0.0
    for tgt in targets:
        ll += _stage_loglik(1.0, S, tgt, mask)
        mask = mask.copy(); mask[rows, tgt] = False
    return -ll / R


def train_model(val_ratio: float = 0.15, features: list | None = None, out_path: str = MODEL_PKL, raw=None):
    import lightgbm as lgb
    FEATURE_COLS = features or globals()["FEATURE_COLS"]  # この関数の中だけ、使う特徴量を差し替える

    if raw is None:
        if not os.path.exists(DATA_CSV):
            print("学習データがありません。")
            return
        raw = pd.read_csv(DATA_CSV, dtype={"hd": str, "登録番号": str})
        if "ST_レース内差" in raw.columns or raw["風速"].max() > 30:
            print("⚠️ 旧形式の race_history.csv です。--days を指定してデータを取り直してください。")
            return
        if any(c in FEATURE_COLS for c in RACER_COLS):
            raw = add_racer_history_features(raw)
    df = _prepare_training_frame(raw)
    # 1・2・3着が揃っているレースだけ使う（F・欠場などで欠けたレースを除く）
    r = df["着順"].to_numpy().reshape(-1, 6)
    ok = ((r == 1).sum(1) == 1) & ((r == 2).sum(1) == 1) & ((r == 3).sum(1) == 1)
    df = df[np.repeat(ok, 6)].reset_index(drop=True)

    days = sorted(df["hd"].unique())
    n_val = max(1, int(len(days) * val_ratio))
    val_days = set(days[-n_val:])
    tr = df[~df["hd"].isin(val_days)].reset_index(drop=True)
    va = df[df["hd"].isin(val_days)].reset_index(drop=True)
    print(f"学習: {len(tr)//6} レース（{days[0]}〜） / 検証: {len(va)//6} レース（直近{n_val}日）")

    tr_t, va_t = _top3_targets(tr), _top3_targets(va)
    dtr = lgb.Dataset(tr[FEATURE_COLS], label=tr["label"], categorical_feature=["jcd"], free_raw_data=False)
    dva = lgb.Dataset(va[FEATURE_COLS], label=va["label"], categorical_feature=["jcd"], reference=dtr, free_raw_data=False)

    def fobj(preds, data):
        return pl_top3_objective(preds, tr_t if data is dtr else va_t)

    def feval(preds, data):
        t = tr_t if data is dtr else va_t
        return "pl_top3_logloss", pl_top3_logloss(preds, t), False

    params = {
        "objective": fobj,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "seed": 42,
        "verbose": -1,
        "metric": "None",
    }
    booster = lgb.train(
        params, dtr, num_boost_round=3000,
        valid_sets=[dva], valid_names=["valid"], feval=feval,
        callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(100)],
    )
    print(f"best_iteration: {booster.best_iteration}")

    S, f, s, t = _race_matrices(va, booster.predict(va[FEATURE_COLS], num_iteration=booster.best_iteration))
    temps = fit_temperatures(S, f, s, t)
    metrics = evaluate(S, f, s, t, temps)
    print(f"温度パラメータ (1着, 2着, 3着): {tuple(round(x, 3) for x in temps)}")
    print("=== 検証データでの成績（学習に使っていない直近期間） ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    imp = pd.Series(booster.feature_importance(importance_type="gain"), index=FEATURE_COLS).sort_values(ascending=False)
    print("=== 特徴量重要度（gain） ===")
    print((imp / imp.sum() * 100).round(1).to_string())

    bundle = {
        "version": MODEL_VERSION,
        # 最良の本数までの木だけを残したモデル（読み込み側は普通に predict(X) するだけでよい）
        "model": lgb.Booster(model_str=booster.model_to_string(num_iteration=booster.best_iteration)),
        "features": FEATURE_COLS,
        "temps": temps,
        "val_metrics": metrics,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    with open(out_path, "wb") as fp:
        pickle.dump(bundle, fp)
    print(f"AIモデルを {out_path} に保存しました")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=365, help="学習に使う過去日数（初回は時間がかかりますが2回目以降はキャッシュ）")
    parser.add_argument("--skip-download", action="store_true", help="race_history.csv をそのまま使って学習だけ行う")
    parser.add_argument("--compare", action="store_true",
                        help="今の特徴量と、選手の傾向を足した特徴量の2つを同じ条件で学習して比べる。"
                             "新しいモデルは kyotei_lgb_model_new.pkl に保存（本番のモデルは上書きしない）")
    args = parser.parse_args()
    if not args.skip_download:
        collect_bulk_history(days_back=args.days)
    if args.compare:
        raw = pd.read_csv(DATA_CSV, dtype={"hd": str, "登録番号": str})
        print("選手の傾向を計算中...")
        raw = add_racer_history_features(raw)
        print("\n########## ① 今の特徴量 ##########")
        m_old = train_model(features=LEGACY_FEATURE_COLS, out_path="kyotei_lgb_model_legacy_check.pkl", raw=raw)
        print("\n########## ② 選手の傾向を追加 ##########")
        m_new = train_model(features=FEATURE_COLS, out_path="kyotei_lgb_model_new.pkl", raw=raw)
        print("\n========== 比較（同じ検証期間） ==========")
        keys = [k for k in m_new if isinstance(m_new[k], float)]
        print(pd.DataFrame({"① 今": [m_old[k] for k in keys], "② 選手の傾向あり": [m_new[k] for k in keys]},
                           index=keys).round(4).to_string())
        print("※ 3連単loglossは小さいほど良い、それ以外は大きいほど良い")
    else:
        train_model()
