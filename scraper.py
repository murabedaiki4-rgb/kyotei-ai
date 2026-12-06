import re
import time
import warnings
import requests
import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

JCD_MAP = {
    "01": "桐生", "02": "戸田", "03": "江戸川", "04": "平和島", "05": "多摩川", "06": "浜名湖",
    "07": "蒲郡", "08": "常滑", "09": "津", "10": "三国", "11": "びわこ", "12": "住之江",
    "13": "尼崎", "14": "鳴門", "15": "丸亀", "16": "児島", "17": "宮島", "18": "徳山",
    "19": "下関", "20": "若松", "21": "芦屋", "22": "福岡", "23": "唐津", "24": "大村"
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

def fetch_soup(url: str) -> BeautifulSoup:
    time.sleep(0.3)
    res = requests.get(url, headers=HEADERS, timeout=12)
    res.raise_for_status()
    return BeautifulSoup(res.content, "lxml")

def get_racelist(hd: str, jcd: str, rno: int) -> dict:
    """出走表（選手データ・モーター・平均ST・締切時刻）を取得"""
    url = f"https://www.boatrace.jp/owpc/pc/race/racelist?rno={rno}&jcd={jcd}&hd={hd}"
    soup = fetch_soup(url)

    deadline = "不明"
    # 1R〜12Rが横並びになっている締切一覧テーブルから rno に対応する時刻を取得
    for table in soup.select("table"):
        rows = table.select("tr")
        for r_idx, tr in enumerate(rows):
            cells = [c.get_text(" ", strip=True) for c in tr.select("th, td")]
            target_col = None
            for c_idx, txt in enumerate(cells):
                if re.fullmatch(rf"{rno}\s*R?", txt):
                    target_col = c_idx
                    break
            if target_col is not None:
                for check_tr in rows[r_idx : min(r_idx + 3, len(rows))]:
                    check_cells = [c.get_text(" ", strip=True) for c in check_tr.select("th, td")]
                    if target_col < len(check_cells):
                        m = re.search(r"\b(\d{2}:\d{2})\b", check_cells[target_col])
                        if m:
                            deadline = m.group(1)
                            break
            if deadline != "不明":
                break
        if deadline != "不明":
            break

    # 見つからない場合のフォールバック
    if deadline == "不明":
        for td in soup.select("table td"):
            txt = td.get_text(strip=True)
            if re.match(r"^\d{2}:\d{2}$", txt):
                deadline = txt
                break

    boats = []
    tbodies = soup.select("div.table1 table tbody.is-fs12")
    for idx, tb in enumerate(tbodies[:6], start=1):
        txt = tb.get_text(" ", strip=True)
        reg_m = re.search(r"(\d{4})\s*/\s*([AB][12])", txt)
        reg_no = reg_m.group(1) if reg_m else "0000"
        grade = reg_m.group(2) if reg_m else "B1"

        name_el = tb.select_one("div.is-fs18 a")
        name = name_el.get_text(strip=True).replace("\u3000", " ") if name_el else f"選手{idx}"

        st_m = re.search(r"F\d+\s+L\d+\s+(\d+\.\d{2})", txt)
        avg_st = float(st_m.group(1)) if st_m else 0.17

        # tbody内の各tdテキストから勝率・2連率候補を抽出（平均STや体重などの混入を除外）
        td_texts = [td.get_text(" ", strip=True) for td in tb.select("td")]
        rate_vals = []
        for t in td_texts:
            if re.search(r"[FL]\d+", t):
                continue
            for num_str in re.findall(r"\d+\.\d{2}", t):
                val = float(num_str)
                if 0.0 <= val <= 100.0:
                    rate_vals.append(val)

        nat_win = rate_vals[0] if len(rate_vals) > 0 else 5.0
        nat_2ren = rate_vals[1] if len(rate_vals) > 1 else 30.0
        loc_win = rate_vals[2] if len(rate_vals) > 2 else nat_win
        loc_2ren = rate_vals[3] if len(rate_vals) > 3 else nat_2ren
        mot_2ren = rate_vals[5] if len(rate_vals) > 5 else (rate_vals[4] if len(rate_vals) > 4 else 30.0)

        boats.append({
            "枠番": idx,
            "登録番号": reg_no,
            "選手名": name,
            "級別": grade,
            "全国勝率": round(nat_win, 2),
            "全国2連率": round(nat_2ren, 2),
            "当地勝率": round(loc_win, 2),
            "モーター2連率": round(mot_2ren, 2),
            "平均ST": round(avg_st, 2),
        })

    return {"deadline": deadline, "boats": pd.DataFrame(boats)}

def get_beforeinfo(hd: str, jcd: str, rno: int) -> dict:
    """直前情報（展示タイム・チルト・展示進入・展示ST・風速・波高）を取得"""
    url = f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={rno}&jcd={jcd}&hd={hd}"
    soup = fetch_soup(url)

    ex_data = {i: {"展示タイム": 6.80, "チルト": 0.0, "展示進入": i, "展示ST": 0.17} for i in range(1, 7)}

    tbodies = soup.select("div.table1 table tbody.is-fs12")
    for idx, tb in enumerate(tbodies[:6], start=1):
        tds = [td.get_text(strip=True) for td in tb.select("td")]
        for val in tds:
            if re.match(r"^6\.\d{2}$", val):
                ex_data[idx]["展示タイム"] = float(val)
            elif re.match(r"^-?\d\.\d$", val):
                ex_data[idx]["チルト"] = float(val)

    course_rows = soup.select("table.is-w495 tbody tr")
    for course_idx, tr in enumerate(course_rows[:6], start=1):
        boat_el = tr.select_one("span.table1_boatImage1Number")
        st_el = tr.select_one("span.table1_boatImage1Time")
        if boat_el and boat_el.get_text(strip=True).isdigit():
            b_no = int(boat_el.get_text(strip=True))
            if b_no in ex_data:
                ex_data[b_no]["展示進入"] = course_idx
                if st_el:
                    st_txt = st_el.get_text(strip=True)
                    if st_txt.startswith("F"):
                        ex_data[b_no]["展示ST"] = -float("0" + st_txt[1:]) if st_txt[1:].startswith(".") else -0.05
                    elif st_txt.startswith("."):
                        ex_data[b_no]["展示ST"] = float("0" + st_txt)

    weather_txt = soup.get_text(" ", strip=True)
    ws_m = re.search(r"風速\s*(\d+)m", weather_txt)
    wh_m = re.search(r"波高\s*(\d+)cm", weather_txt)
    wind_speed = int(ws_m.group(1)) if ws_m else 2
    wave_height = int(wh_m.group(1)) if wh_m else 2

    return {"ex_data": ex_data, "wind_speed": wind_speed, "wave_height": wave_height}

def get_odds3t(hd: str, jcd: str, rno: int) -> dict:
    """3連単オッズ120通りを取得（20行のオッズ本体テーブルを自動検出して取得）"""
    url = f"https://www.boatrace.jp/owpc/pc/race/odds3t?rno={rno}&jcd={jcd}&hd={hd}"
    soup = fetch_soup(url)

    odds_map = {}
    for table in soup.select("table"):
        tbody = table.select_one("tbody")
        if not tbody:
            continue
        trs = tbody.select("tr")
        if len(trs) < 20:
            continue

        cur_sec = [0] * 6
        rem_sec = [0] * 6
        tmp_map = {}

        for tr in trs:
            tds = tr.select("td")
            idx = 0
            for first in range(1, 7):
                if rem_sec[first - 1] == 0:
                    if idx + 2 >= len(tds):
                        break
                    sec_txt = tds[idx].get_text(strip=True)
                    thd_txt = tds[idx + 1].get_text(strip=True)
                    odd_txt = tds[idx + 2].get_text(strip=True)
                    rs = int(tds[idx].get("rowspan", 1))
                    if sec_txt.isdigit():
                        cur_sec[first - 1] = int(sec_txt)
                    rem_sec[first - 1] = rs - 1
                    idx += 3
                else:
                    if idx + 1 >= len(tds):
                        break
                    thd_txt = tds[idx].get_text(strip=True)
                    odd_txt = tds[idx + 1].get_text(strip=True)
                    rem_sec[first - 1] -= 1
                    idx += 2

                sec = cur_sec[first - 1]
                if sec and thd_txt.isdigit():
                    thd = int(thd_txt)
                    try:
                        val = float(odd_txt.replace(",", ""))
                    except ValueError:
                        val = 0.0
                    if val > 0:
                        tmp_map[f"{first}-{sec}-{thd}"] = val

        if len(tmp_map) >= 60:
            odds_map = tmp_map
            break

    return odds_map