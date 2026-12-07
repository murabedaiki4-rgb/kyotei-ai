import os
import re
import time
import struct
import pickle
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np
import lightgbm as lgb
from scraper import JCD_MAP

DATA_CSV = "race_history.csv"
MODEL_PKL = "kyotei_lgb_model.pkl"
GRADE_MAP = {"A1": 4, "A2": 3, "B1": 2, "B2": 1}

FEATURE_COLS = [
    "枠番", "jcd", "級別数値", "全国勝率", "全国2連率", "当地勝率",
    "モーター2連率", "平均ST", "展示タイム", "チルト", "展示進入", "展示ST",
    "風速", "波高", "勝率_レース内差", "モーター_レース内差",
    "展示タイム_レース内差", "展示タイム順位", "ST_レース内差", "進入変化"
]

def build_features(df_boats: pd.DataFrame, before_info: dict, jcd: str) -> pd.DataFrame:
    """1レース6艇分の特徴量DataFrameを生成（学習・予測共通）"""
    ex_df = pd.DataFrame.from_dict(before_info["ex_data"], orient="index").reset_index().rename(columns={"index": "枠番"})
    df = pd.merge(df_boats, ex_df, on="枠番", how="left")

    df["jcd"] = int(jcd)
    df["級別数値"] = pd.to_numeric(df["級別"].map(GRADE_MAP), errors="coerce").fillna(2).astype(float)
    df["風速"] = pd.to_numeric(before_info.get("wind_speed", 2), errors="coerce")
    df["波高"] = pd.to_numeric(before_info.get("wave_height", 2), errors="coerce")

    num_cols = [
        "枠番", "全国勝率", "全国2連率", "当地勝率", "モーター2連率",
        "平均ST", "展示タイム", "チルト", "展示進入", "展示ST", "風速", "波高"
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        else:
            df[col] = np.nan

    df["展示タイム"] = df["展示タイム"].fillna(df["展示タイム"].mean()).fillna(6.80).astype(float)
    df["チルト"] = df["チルト"].fillna(0.0).astype(float)
    df["展示ST"] = df["展示ST"].fillna(df["平均ST"]).fillna(0.17).astype(float)
    df["展示進入"] = df["展示進入"].fillna(df["枠番"]).astype(float)

    df["勝率_レース内差"] = (df["全国勝率"] - df["全国勝率"].mean()).astype(float)
    df["モーター_レース内差"] = (df["モーター2連率"] - df["モーター2連率"].mean()).astype(float)
    df["展示タイム_レース内差"] = (df["展示タイム"] - df["展示タイム"].mean()).astype(float)
    df["展示タイム順位"] = df["展示タイム"].rank(ascending=True, method="min").astype(float)
    df["ST_レース内差"] = (df["展示ST"] - df["展示ST"].mean()).astype(float)
    df["進入変化"] = (df["展示進入"] - df["枠番"]).astype(float)

    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)

    df["枠番"] = df["枠番"].astype(int)
    df["jcd"] = df["jcd"].astype(int)

    return df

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
    """番組表ファイル(Bファイル)から全場・全レースの選手級別・勝率・モーター2連率を漏れなく抽出"""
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
            clean_line = norm_line.replace(" ", "").replace(" ", "")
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
            grade = m.group(3)
            nat_win = float(m.group(4))
            nat_2ren = float(m.group(5))
            loc_win = float(m.group(6))
            mot_2ren = float(m.group(7))
            b_map[(hd, int(current_jcd), current_rno, boat_no)] = {
                "級別数値": GRADE_MAP.get(grade, 2),
                "全国勝率": nat_win,
                "全国2連率": nat_2ren,
                "当地勝率": loc_win,
                "モーター2連率": mot_2ren,
            }
    return b_map

def parse_k_file(text: str, hd: str, b_map: dict) -> list:
    """競走結果ファイル(Kファイル)と番組表(b_map)を結合して全場・全レースの学習データを生成"""
    rows = []
    current_jcd = None
    current_rno = None
    wind_speed = 0
    wave_height = 0
    race_boats = []

    jcd_rev = {v: k for k, v in JCD_MAP.items()}

    for line in text.splitlines():
        bgn_m = re.match(r"^(\d{2})KBGN", line.strip())
        if bgn_m and bgn_m.group(1) in JCD_MAP:
            current_jcd = bgn_m.group(1)
            continue

        if "［成績］" in line:
            clean_head = line.split("［成績］")[0].replace(" ", "").replace(" ", "")
            for name, code in jcd_rev.items():
                if name in clean_head:
                    current_jcd = code
                    break

        r_match = re.match(r"^\s*(\d{1,2})R\s+", line)
        if r_match and current_jcd:
            if len(race_boats) == 6:
                rows.extend(_finalize_race(race_boats, hd, current_jcd, current_rno, wind_speed, wave_height, b_map))
            current_rno = int(r_match.group(1))
            race_boats = []
            ws = re.search(r"(\d+)m", line)
            wh = re.search(r"(\d+)cm", line)
            wind_speed = int(ws.group(1)) if ws else 0
            wave_height = int(wh.group(1)) if wh else 0
            continue

        m = re.match(
            r"^\s*(0[1-6]|[A-Z0-9\u4e00-\u9fff]{1,2})\s+([1-6])\s+(\d{4})\s+.+?\s+\d+\s+\d+\s+(\d+\.\d{2})\s+([1-6])\s+(F?\d*\.\d{2})",
            line
        )
        if m and current_jcd and current_rno:
            rank_str = m.group(1)
            rank = int(rank_str) if rank_str.startswith("0") else 6
            boat_no = int(m.group(2))
            reg_no = m.group(3)
            ex_time = float(m.group(4))
            course = int(m.group(5))
            st_raw = m.group(6)
            if st_raw.startswith("F"):
                st = -float("0" + st_raw[1:]) if st_raw[1:].startswith(".") else -float(st_raw[1:])
            else:
                st = float("0" + st_raw) if st_raw.startswith(".") else float(st_raw)
            race_boats.append({
                "枠番": boat_no, "登録番号": reg_no, "着順": rank,
                "展示タイム": ex_time, "展示進入": course, "展示ST": st
            })

    if len(race_boats) == 6 and current_jcd and current_rno:
        rows.extend(_finalize_race(race_boats, hd, current_jcd, current_rno, wind_speed, wave_height, b_map))

    return rows

def _finalize_race(boats: list, hd: str, jcd: str, rno: int, wind: int, wave: int, b_map: dict) -> list:
    df = pd.DataFrame(boats).sort_values("枠番").reset_index(drop=True)
    if len(df) != 6:
        return []

    jcd_int = int(jcd)
    grades, nat_wins, nat_2rens, loc_wins, mot_2rens = [], [], [], [], []
    matched_count = 0

    for b in df["枠番"]:
        info = b_map.get((hd, jcd_int, rno, int(b)))
        if info:
            matched_count += 1
            grades.append(info["級別数値"])
            nat_wins.append(info["全国勝率"])
            nat_2rens.append(info["全国2連率"])
            loc_wins.append(info["当地勝率"])
            mot_2rens.append(info["モーター2連率"])
        else:
            grades.append(2)
            nat_wins.append(5.5)
            nat_2rens.append(35.0)
            loc_wins.append(5.5)
            mot_2rens.append(35.0)

    if matched_count < 6:
        return []

    df["hd"] = hd
    df["jcd"] = jcd_int
    df["rno"] = rno
    df["級別数値"] = grades
    df["全国勝率"] = nat_wins
    df["全国2連率"] = nat_2rens
    df["当地勝率"] = loc_wins
    df["モーター2連率"] = mot_2rens
    df["平均ST"] = df["展示ST"]
    df["チルト"] = 0.0
    df["風速"] = wind
    df["波高"] = wave

    df["勝率_レース内差"] = df["全国勝率"] - df["全国勝率"].mean()
    df["モーター_レース内差"] = df["モーター2連率"] - df["モーター2連率"].mean()
    df["展示タイム_レース内差"] = df["展示タイム"] - df["展示タイム"].mean()
    df["展示タイム順位"] = df["展示タイム"].rank(ascending=True, method="min")
    df["ST_レース内差"] = df["展示ST"] - df["展示ST"].mean()
    df["進入変化"] = df["展示進入"] - df["枠番"]
    return df.to_dict("records")

def collect_bulk_history(days_back: int = 30):
    """公式Kファイル（結果）とBファイル（番組表）を同時取得・結合して学習データを構築"""
    all_rows = []
    today = datetime.now()
    for d in range(1, days_back + 1):
        dt = today - timedelta(days=d)
        ym = dt.strftime("%Y%m")
        ymd_short = dt.strftime("%y%m%d")
        hd = dt.strftime("%Y%m%d")
        url_k = f"https://www1.mbrace.or.jp/od2/K/{ym}/k{ymd_short}.lzh"
        url_b = f"https://www1.mbrace.or.jp/od2/B/{ym}/b{ymd_short}.lzh"
        try:
            time.sleep(0.3)
            txt_b = download_lzh_text(url_b)
            txt_k = download_lzh_text(url_k)
            if txt_b and txt_k:
                b_map = parse_b_file(txt_b, hd)
                rows = parse_k_file(txt_k, hd, b_map)
                all_rows.extend(rows)
                print(f"{hd}: {len(rows)//6} レース結合完了（選手データ {len(b_map)//6} R分）")
        except Exception as e:
            print(f"{hd}: スキップ ({e})")

    if all_rows:
        df = pd.DataFrame(all_rows)
        df.to_csv(DATA_CSV, index=False, encoding="utf-8-sig")
        print(f"\n合計 {len(df)//6} レース（選手勝率・モーター結合済）を {DATA_CSV} に保存しました！")

def train_model():
    if not os.path.exists(DATA_CSV):
        print("学習データがありません。")
        return

    df = pd.read_csv(DATA_CSV)
    df["jcd"] = df["jcd"].astype(int)
    print(f"学習データ読み込み: 全 {len(df)//6} レース分")

    X = df[FEATURE_COLS]
    models = {}
    for target_rank in [1, 2, 3]:
        y = (df["着順"] <= target_rank).astype(int)
        model = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1
        )
        model.fit(X, y)
        models[f"top{target_rank}"] = model

    with open(MODEL_PKL, "wb") as f:
        pickle.dump({"models": models, "features": FEATURE_COLS}, f)
    print(f"AIモデルの再学習が完了し、{MODEL_PKL} に保存しました！")

if __name__ == "__main__":
    collect_bulk_history(days_back=30)
    train_model()