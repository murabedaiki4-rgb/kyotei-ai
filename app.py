import os
import re
import time
import traceback
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import streamlit as st
import pandas as pd
from scraper import JCD_MAP
from train import get_daily_schedule_fast
from predictor import BET_CONFIG
from logger import (
    read_logs,
    read_archive,
    read_results,
    read_race_info,
    get_existing_prediction,
    get_daily_venue_stats,
    get_monthly_venue_stats,
)

# このアプリは公式サイトに直接アクセスしない（クラウドからは弾かれるため）。
# 予想・結果の照合は PC の auto_bot.py が行い、Googleスプレッドシートに書き込む。
# アプリはスプレッドシートを読んで表示するだけ。

JST = ZoneInfo("Asia/Tokyo")

def now_jst() -> datetime:
    return datetime.now(JST)

def _round2(val, default: float = 0.0) -> float:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return round(float(default), 2)
    try:
        return round(float(val), 2)
    except Exception:
        return round(float(default), 2)

st.set_page_config(page_title="競艇3連単期待値AI（公式予想）", layout="wide")

BOAT_COLORS = {
    1: {"bg": "#FFFFFF", "fg": "#111111", "border": "#CCCCCC", "name": "1号艇(白)"},
    2: {"bg": "#222222", "fg": "#FFFFFF", "border": "#222222", "name": "2号艇(黒)"},
    3: {"bg": "#E60012", "fg": "#FFFFFF", "border": "#E60012", "name": "3号艇(赤)"},
    4: {"bg": "#0068B7", "fg": "#FFFFFF", "border": "#0068B7", "name": "4号艇(青)"},
    5: {"bg": "#FFF100", "fg": "#111111", "border": "#E5D500", "name": "5号艇(黄)"},
    6: {"bg": "#009944", "fg": "#FFFFFF", "border": "#009944", "name": "6号艇(緑)"},
}

st.markdown("""
<style>
.boat-badge {
    display: inline-block;
    width: 30px;
    height: 30px;
    line-height: 28px;
    text-align: center;
    font-weight: 800;
    font-size: 15px;
    border-radius: 6px;
    margin: 2px 3px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.25);
}
.boat-badge-sm {
    display: inline-block;
    width: 24px;
    height: 24px;
    line-height: 22px;
    text-align: center;
    font-weight: 800;
    font-size: 13px;
    border-radius: 5px;
    margin: 0 1px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.2);
}
.form-box {
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 14px;
    box-shadow: 0 3px 10px rgba(0,0,0,0.07);
}
.form-main {
    background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
    border: 2px solid #2563eb;
}
.form-ana {
    background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
    border: 2px solid #d97706;
}
.form-skip {
    background: linear-gradient(135deg, #f1f5f9 0%, #e2e8f0 100%);
    border: 2px dashed #94a3b8;
    color: #475569;
}
.form-row {
    display: flex;
    align-items: center;
    padding: 8px 12px;
    background: #ffffff;
    border-radius: 8px;
    margin-bottom: 6px;
    gap: 14px;
}
.form-label {
    font-weight: 800;
    width: 65px;
    color: #334155;
    font-size: 14px;
}
.mascot-box {
    display: flex;
    align-items: center;
    background: linear-gradient(135deg, #e0f2fe 0%, #f0f9ff 100%);
    border: 2px solid #38bdf8;
    border-radius: 16px;
    padding: 12px 18px;
    margin-bottom: 18px;
    gap: 16px;
}
.mascot-speech {
    background: #ffffff;
    border-radius: 12px;
    padding: 10px 16px;
    font-size: 15px;
    font-weight: 600;
    color: #0f172a;
    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    flex: 1;
}
.nowrap-meta {
    white-space: nowrap;
}
.pick-card {
    border: 2px solid #38bdf8;
    border-radius: 16px;
    overflow: hidden;
    background: #ffffff;
    box-shadow: 0 3px 10px rgba(0,0,0,0.07);
    margin-bottom: 16px;
}
.pick-head {
    background: linear-gradient(90deg, #0284c7 0%, #38bdf8 100%);
    color: #ffffff;
    font-weight: 900;
    font-size: 18px;
    text-align: center;
    padding: 8px 12px;
    letter-spacing: 2px;
}
.pick-row {
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 14px 18px;
    border-bottom: 1px dashed #cbd5e1;
}
.pick-row:last-child { border-bottom: none; }
.pick-side {
    width: 108px;
    flex-shrink: 0;
    text-align: center;
}
.pick-tag {
    display: inline-block;
    margin-top: 4px;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 800;
    color: #ffffff;
    white-space: nowrap;
}
.pick-main-col { flex: 1; min-width: 0; }
.pick-comment {
    background: #fef9c3;
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 14px;
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 8px;
}
.pick-line {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 4px;
}
.pick-kind {
    font-size: 13px;
    font-weight: 800;
    color: #475569;
    margin-right: 10px;
}
.pick-sep {
    font-size: 26px;
    font-weight: 900;
    color: #334155;
    margin: 0 6px;
}
.boat-ball {
    display: inline-block;
    width: 38px;
    height: 38px;
    line-height: 34px;
    border-radius: 50%;
    text-align: center;
    font-weight: 900;
    font-size: 21px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.25);
}
.pick-meta {
    font-size: 12px;
    color: #64748b;
    margin-top: 6px;
}
.pick-line { flex-wrap: nowrap; }
.stake-line { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 6px; margin-top: 6px; font-size: 12px; }
.stake-title { background: #0f766e; color: #fff; font-weight: 800; border-radius: 6px; padding: 1px 7px; }
.stake-chip { background: #ecfdf5; border: 1px solid #a7f3d0; color: #065f46; border-radius: 6px; padding: 1px 7px; white-space: nowrap; }
.stake-rest { color: #64748b; }
.boat-ball.nerai-mini { width: 24px; height: 24px; line-height: 20px; font-size: 13px; vertical-align: middle; }
.info-wrap { overflow-x: auto; margin: -6px 0 16px; }
.info-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    white-space: nowrap;
}
.info-table th {
    background: #f1f5f9; color: #475569; font-weight: 700;
    padding: 5px 8px; text-align: center; border-bottom: 1px solid #e2e8f0;
}
.info-table td { padding: 4px 8px; text-align: center; border-bottom: 1px solid #f1f5f9; }
.info-table td.name { text-align: left; font-weight: 700; }
.info-hot { background: #fee2e2; color: #b91c1c; font-weight: 800; border-radius: 4px; padding: 0 4px; }
.info-good { background: #dcfce7; color: #166534; font-weight: 800; border-radius: 4px; padding: 0 4px; }
@media (max-width: 640px) { .info-table { font-size: 11px; } .info-table th, .info-table td { padding: 3px 4px; } }
@media (max-width: 640px) {
    .pick-head { font-size: 15px; letter-spacing: 0; padding: 6px 8px; }
    .pick-row { flex-direction: column; align-items: stretch; gap: 6px; padding: 10px 10px; }
    .pick-side { width: auto; text-align: left; }
    .pick-side svg { display: none; }
    .pick-tag { margin-top: 0; }
    .pick-comment { font-size: 13px; padding: 5px 8px; margin-bottom: 6px; }
    .pick-line { gap: 2px; flex-wrap: nowrap; }
    .pick-kind { display: block; width: 100%; margin: 0 0 2px; font-size: 12px; }
    .pick-line-wrap { display: block; }
    .boat-ball {
        width: min(30px, 6vw);
        height: min(30px, 6vw);
        line-height: calc(min(30px, 6vw) - 4px);
        font-size: min(17px, 3.7vw);
        border-width: 1.5px !important;
    }
    .pick-sep { font-size: min(20px, 5vw); margin: 0 2px; }
    .pick-meta { font-size: 11px; }
}
.hit-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
    margin: 6px 0 18px 0;
    background: #ffffff;
    border-radius: 10px;
    overflow: hidden;
    box-shadow: 0 2px 6px rgba(0,0,0,0.05);
}
.hit-table th {
    background: #f1f5f9;
    color: #334155;
    font-weight: 700;
    padding: 9px 12px;
    border-bottom: 2px solid #cbd5e1;
    text-align: left;
    white-space: nowrap;
}
.hit-table td {
    padding: 9px 12px;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: middle;
}
.hit-table tr:last-child td {
    border-bottom: none;
}
</style>
""", unsafe_allow_html=True)

def get_mascot_svg(size: int = 72, mood: str = "normal") -> str:
    """AIちゃん（クジラ）。mood="fierce" で穴目用のちょっと怖い顔"""
    body = "#1d4ed8" if mood == "fierce" else "#2563eb"
    bg = {"fierce": "#fee2e2", "sparkle": "#fef3c7"}.get(mood, "#e0f2fe")
    common = (
        f'<svg width="{size}" height="{size}" viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg">'
        f'<circle cx="60" cy="60" r="56" fill="{bg}"/>'
        '<path d="M14 92 Q35 84 60 92 T106 92 L106 110 Q60 122 14 110 Z" fill="#7dd3fc"/>'
        '<path d="M60 30 Q56 20 50 18 M60 30 Q60 18 60 14 M60 30 Q64 20 70 18" stroke="#38bdf8" stroke-width="4" fill="none" stroke-linecap="round"/>'
        '<circle cx="50" cy="16" r="3" fill="#38bdf8"/><circle cx="60" cy="12" r="3" fill="#38bdf8"/><circle cx="70" cy="16" r="3" fill="#38bdf8"/>'
        f'<path d="M90 70 Q104 58 108 46 Q98 52 94 52 Q100 44 98 34 Q90 46 88 58" fill="{body}" stroke="#0f172a" stroke-width="3" stroke-linejoin="round"/>'
        f'<path d="M18 66 Q18 34 54 32 Q90 32 92 66 Q92 90 58 92 Q20 92 18 66 Z" fill="{body}" stroke="#0f172a" stroke-width="3"/>'
        '<path d="M22 72 Q40 88 60 88 Q82 88 90 72 Q78 80 58 80 Q36 80 22 72 Z" fill="#bfdbfe" stroke="#0f172a" stroke-width="2"/>'
        '<path d="M30 74 L30 82 M38 77 L38 85 M46 79 L46 87" stroke="#93c5fd" stroke-width="2"/>'
    )
    if mood == "sparkle":
        star = lambda x, y, r: (f'<path d="M{x} {y - r} L{x + r * 0.3} {y - r * 0.3} L{x + r} {y} L{x + r * 0.3} {y + r * 0.3} '
                                f'L{x} {y + r} L{x - r * 0.3} {y + r * 0.3} L{x - r} {y} L{x - r * 0.3} {y - r * 0.3} Z" '
                                f'fill="#facc15" stroke="#ca8a04" stroke-width="1"/>')
        face = (
            # 星の目
            '<circle cx="40" cy="56" r="8" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>'
            '<circle cx="64" cy="56" r="8" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>'
            + star(40, 56, 6) + star(64, 56, 6) +
            # 大きく笑う口
            '<path d="M44 66 Q52 76 60 66 Z" fill="#f87171" stroke="#0f172a" stroke-width="2" stroke-linejoin="round"/>'
            '<circle cx="31" cy="66" r="3.5" fill="#f9a8d4"/><circle cx="73" cy="66" r="3.5" fill="#f9a8d4"/>'
            # まわりのキラキラ
            + star(18, 30, 7) + star(100, 22, 6) + star(106, 84, 5) + star(14, 58, 4) + star(84, 30, 4)
        )
    elif mood == "fierce":
        face = (
            # 吊り上がった眉
            '<path d="M31 46 L47 52" stroke="#0f172a" stroke-width="4" stroke-linecap="round"/>'
            '<path d="M73 46 L57 52" stroke="#0f172a" stroke-width="4" stroke-linecap="round"/>'
            # 細めた目（上まぶたで半分隠す）
            '<path d="M33 57 Q40 52 47 57 Q40 62 33 57 Z" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>'
            '<circle cx="41" cy="57.5" r="2.6" fill="#0f172a"/>'
            '<path d="M57 57 Q64 52 71 57 Q64 62 57 57 Z" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>'
            '<circle cx="63" cy="57.5" r="2.6" fill="#0f172a"/>'
            # ニヤリと笑う口と牙
            '<path d="M44 68 Q54 74 64 66" stroke="#0f172a" stroke-width="2.8" fill="none" stroke-linecap="round"/>'
            '<path d="M58 70 L60 74.5 L62 69" fill="#ffffff" stroke="#0f172a" stroke-width="1.5" stroke-linejoin="round"/>'
        )
    else:
        face = (
            '<circle cx="40" cy="56" r="7" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>'
            '<circle cx="41" cy="57" r="3.5" fill="#0f172a"/><circle cx="42.5" cy="55" r="1.2" fill="#ffffff"/>'
            '<circle cx="64" cy="56" r="7" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>'
            '<circle cx="65" cy="57" r="3.5" fill="#0f172a"/><circle cx="66.5" cy="55" r="1.2" fill="#ffffff"/>'
            '<path d="M46 67 Q52 72 58 67" stroke="#0f172a" stroke-width="2.5" fill="none" stroke-linecap="round"/>'
            '<circle cx="32" cy="66" r="3.5" fill="#f9a8d4"/><circle cx="72" cy="66" r="3.5" fill="#f9a8d4"/>'
        )
    return common + face + '</svg>'

def render_mascot(message: str):
    html = (
        f'<div class="mascot-box">'
        f'<div>{get_mascot_svg(72)}</div>'
        f'<div class="mascot-speech">'
        f'<div style="font-size:12px; color:#0284c7; margin-bottom:2px;">AIちゃん</div>'
        f'{message}'
        f'</div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)

def refund_boats_of(combos: list, refund_flags: list) -> list:
    """返還になった艇: 返還の買い目には出てくるが、返還でない買い目には一度も出てこない艇"""
    ref = [str(c).split("-") for c, f in zip(combos, refund_flags) if f]
    other = {b for c, f in zip(combos, refund_flags) if not f for b in str(c).split("-")}
    boats = {b for c in ref for b in c} - other
    if not other and ref:  # 全部が返還のときは、全部の買い目に共通する艇
        boats = set(ref[0]).intersection(*map(set, ref))
    return sorted(int(b) for b in boats if b and b in "123456")


def boat_badge_html(boat_no: int, small: bool = False) -> str:
    c = BOAT_COLORS.get(int(boat_no), {"bg": "#eee", "fg": "#000", "border": "#ccc"})
    cls = "boat-badge-sm" if small else "boat-badge"
    return f'<span class="{cls}" style="background:{c["bg"]}; color:{c["fg"]}; border:1.5px solid {c["border"]};">{boat_no}</span>'

def render_combo_badges_html(combo_str: str) -> str:
    """'3-1-5' などの買い目を艇番カラー凡例バッジに変換する"""
    digits = re.findall(r"[1-6]", str(combo_str))
    if not digits:
        return str(combo_str)
    parts = [boat_badge_html(int(d), small=True) for d in digits]
    return f'<span style="display:inline-flex; align-items:center; gap:2px; vertical-align:middle;">{"-".join(parts)}</span>'

def _clean_venue_name_no_num(raw_venue: str) -> str:
    s = str(raw_venue or "").strip()
    s = re.sub(r"^\s*\d+\s*[:：\-]?\s*", "", s)
    return s.strip()

def _get_payout_color(payout_val: int) -> str:
    """払戻額帯ごとの数字色:
    1000円未満: 青 / 1000〜4999円: 黒 / 5000〜9999円: 赤 / 10000円以上: 黄
    """
    if payout_val < 1000:
        return "#1D4ED8"   # 青（1000円未満）
    if payout_val < 5000:
        return "#111111"   # 黒（1000円以上5000円未満）
    if payout_val < 10000:
        return "#DC2626"   # 赤（5000円以上10000円未満）
    return "#CA8A04"       # 黄（10000円以上・万舟）

def render_today_hit_races(day_logs: pd.DataFrame):
    """本日の的中レースを1レース1行で表示する（投資額は同一レースの全買い目合計）"""
    st.subheader("本日の的中レース")

    if day_logs is None or day_logs.empty:
        st.caption("本日の的中レースはまだありません。")
        return

    df = day_logs.copy()

    stake_col = next((c for c in ["投資額", "賭け金", "金額"] if c in df.columns), None)
    payout_col = next((c for c in ["払戻金", "払戻", "払戻額"] if c in df.columns), None)
    rno_col = next((c for c in ["rno", "R", "レース"] if c in df.columns), None)
    combo_col = next((c for c in ["買い目", "組合せ"] if c in df.columns), None)

    if stake_col is None or payout_col is None or rno_col is None or combo_col is None:
        st.caption("本日の的中レースはまだありません。")
        return

    df["_stake"] = pd.to_numeric(df[stake_col], errors="coerce").fillna(0).astype(int)
    df["_payout"] = pd.to_numeric(df[payout_col], errors="coerce").fillna(0).astype(int)
    df["_rno_num"] = pd.to_numeric(
        df[rno_col].astype(str).str.extract(r"(\d+)", expand=False),
        errors="coerce"
    ).fillna(0).astype(int)

    def _resolve_venue(row):
        if "jcd" in row and pd.notna(row["jcd"]):
            jcd_pad = str(row["jcd"]).zfill(2)
            if jcd_pad in JCD_MAP:
                return JCD_MAP[jcd_pad]
        for cand in ["競艇場", "場名", "会場"]:
            if cand in row and pd.notna(row[cand]):
                cleaned = _clean_venue_name_no_num(row[cand])
                if cleaned:
                    return cleaned
        return str(row.get("jcd", ""))

    df["_venue"] = df.apply(_resolve_venue, axis=1)
    df["_race_key"] = df["_venue"].astype(str) + "_" + df["_rno_num"].astype(str)

    # 同一レースの全買い目（的中・不的中問わず）の投資額合計を算出
    race_stake_map = df.groupby("_race_key")["_stake"].sum().to_dict()

    if "確定済" in df.columns:
        settled_mask = df["確定済"].astype(str).str.lower().isin(["true", "1", "yes"])
        if settled_mask.any():
            df = df[settled_mask].copy()

    if "的中" in df.columns:
        is_hit = df["的中"].astype(str).str.lower().isin(["true", "1", "yes", "的中", "hit"])
    else:
        is_hit = df["_payout"] > 0
    # 返還（欠場・フライング・出遅れの艇を含む買い目）: 的中ではないが賭け金が戻っている行
    df["_refund"] = (~is_hit) & (df["_payout"] > 0)
    race_rows = df.groupby("_race_key").size().to_dict()
    race_refunds = df[df["_refund"]].groupby("_race_key").size().to_dict()

    race_refund_boats = {k: refund_boats_of(g[combo_col].tolist(), g["_refund"].tolist())
                         for k, g in df[df["_race_key"].isin(race_refunds)].groupby("_race_key")}

    hit_df = df[is_hit | df["_refund"]].copy()
    if hit_df.empty:
        st.caption("本日の的中レースはまだありません。")
        return

    hit_df["_race_label"] = hit_df["_rno_num"].apply(lambda n: f"{n}R" if n > 0 else "-")
    hit_df["_combo"] = hit_df[combo_col].astype(str).str.strip().where(~hit_df["_refund"], "")

    grouped = (
        hit_df.groupby(["_race_key", "_venue", "_rno_num", "_race_label"], sort=False, as_index=False)
        .agg(
            _hit_combos=("_combo", lambda s: " / ".join(dict.fromkeys([x for x in s if x]))),
            _payout=("_payout", "sum"),
        )
    )

    rows_html = []
    for _, r in grouped.iterrows():
        race_key = r["_race_key"]
        race_invest_val = int(race_stake_map.get(race_key, 0))
        payout_val = int(r["_payout"])
        plus_bag = '<span title="収支プラス" style="margin-right:4px;">💰</span>' if (payout_val - race_invest_val) > 0 else ""
        payout_color = _get_payout_color(payout_val)
        n_ref = int(race_refunds.get(race_key, 0))
        refund_html = ""
        if n_ref:
            rb = race_refund_boats.get(race_key, [])
            icons = "".join(boat_badge_html(b) for b in rb)
            refund_html = (f'<div style="margin-top:4px; white-space:nowrap;">{icons}'
                           f'<span style="color:#64748b; font-size:12px; margin-left:3px;">返還</span></div>')
        if r["_hit_combos"]:
            # 的中の買い目が1行目、返還は2行目（スマホで崩れないように）
            combo_badges = f'<div>{render_combo_badges_html(r["_hit_combos"])}</div>{refund_html}'
        else:
            combo_badges = refund_html
        rows_html.append(
            f"<tr>"
            f"<td style='font-weight:700;'>{r['_venue']}</td>"
            f"<td>{r['_race_label']}</td>"
            f"<td>{combo_badges}</td>"
            f"<td style='text-align:right;'>{race_invest_val:,}円</td>"
            f"<td style='text-align:right; font-weight:700; color:{payout_color};'>{plus_bag}{payout_val:,}円</td>"
            f"</tr>"
        )

    table_html = (
        "<table class='hit-table'>"
        "<thead><tr>"
        "<th>場所</th>"
        "<th>レース数</th>"
        "<th>的中買い目</th>"
        "<th style='text-align:right;'>投資額</th>"
        "<th style='text-align:right;'>払戻額</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
    )
    st.markdown(table_html, unsafe_allow_html=True)

def _badges(digits: str) -> str:
    return "".join(boat_badge_html(int(d)) for d in str(digits) if d in "123456")

def render_formation_box(title: str, g1: list, g2: list, g3: list, n_pts: int, sum_prob: float, avg_ev: float,
                         rec_time: str | None = None, is_main: bool = True,
                         notation: str = "", comment: str = ""):
    """買い目の表示。フォーメーションは1着/2着/3着の3段、折り返し・BOXは専用の表示。
    下に展開予想（ひとこと）を出す。"""
    box_cls = "form-main" if is_main else "form-ana"
    tag_color = "#1d4ed8" if is_main else "#b45309"
    if not notation:
        notation = f"{''.join(map(str, g1))}-{''.join(map(str, g2))}-{''.join(map(str, g3))}"
    lock = "🔒 " if rec_time else ""
    time_html = f' ／ <span class="nowrap-meta">確定: <b>{rec_time}</b></span>' if rec_time else ""
    shown = notation.replace("-", " - ").replace("=", " ＝ ")

    if notation.endswith("BOX"):
        body = (f'<div class="form-row"><div class="form-label">BOX</div><div>{_badges(notation[:-3])}</div></div>'
                f'<div style="font-size:12px; color:#475569; margin:2px 4px 6px;">この艇の中で1〜3着の順番はどれでも的中</div>')
    elif "=" in notation and notation.index("=") < notation.index("-"):
        # 3=4-156 : 1・2着が裏表
        ab, rest = notation.split("-", 1)
        x, y = ab.split("=")
        body = (f'<div class="form-row"><div class="form-label">1・2着</div><div>{_badges(x)} ＝ {_badges(y)}</div></div>'
                f'<div class="form-row"><div class="form-label">3着</div><div>{_badges(rest)}</div></div>'
                f'<div style="font-size:12px; color:#475569; margin:2px 4px 6px;">1着と2着は{x}・{y}のどちらが先でも的中</div>')
    elif "=" in notation:
        # 3-156=4 : 1着固定、2・3着が裏表
        a1, rest = notation.split("-", 1)
        others, axis = rest.split("=")
        body = (f'<div class="form-row"><div class="form-label">1着</div><div>{_badges(a1)}</div></div>'
                f'<div class="form-row"><div class="form-label">2・3着</div><div>{_badges(axis)} ＝ {_badges(others)}</div></div>'
                f'<div style="font-size:12px; color:#475569; margin:2px 4px 6px;">{axis}号艇が2着でも3着でも的中（相手は{others}）</div>')
    else:
        p = notation.split("-")
        body = "".join(
            f'<div class="form-row"><div class="form-label">{lbl}</div><div>{_badges(d)}</div></div>'
            for lbl, d in zip(["1着", "2着", "3着"], p)
        )
    comment_html = (
        f'<div style="margin-top:10px; padding:10px 14px; background:#ffffff; border-radius:10px; '
        f'border-left:5px solid {tag_color}; font-size:15px; font-weight:800; color:#0f172a;">'
        f'🗣 展開予想：{comment}</div>'
    ) if comment else ""
    panel_html = (
        f'<div class="form-box {box_cls}">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">'
        f'<div style="font-size:18px; font-weight:900; color:{tag_color};">{lock}{title} 【{shown}】（計 {n_pts}点）</div>'
        f'<div style="font-size:12px; font-weight:700; color:#334155;">'
        f'合成的中率: <b>{_round2(sum_prob):.2f}%</b> ／ 平均EV: <b>{_round2(avg_ev):.2f}</b>{time_html}'
        f'</div></div>'
        f'{body}{comment_html}'
        f'</div>'
    )
    st.markdown(panel_html, unsafe_allow_html=True)

def render_no_ana_box():
    st.markdown(
        '<div class="form-box form-skip">'
        '<div style="font-size:18px; font-weight:900; margin-bottom:8px;">穴目フォーメーション 【なし】</div>'
        '<div style="font-size:14px;">本線が硬いレース（1着、または1・2着が鉄板）なので、穴目は出さずに本線で勝負します。</div>'
        '</div>',
        unsafe_allow_html=True
    )

def _render_saved_group(title: str, group_df: pd.DataFrame, rec_time: str, is_main: bool):
    """保存済みの買い目（1点ずつの行）からフォーメーションを復元して表示"""
    combos = [str(c) for c in group_df["買い目"].tolist()]
    g1 = sorted({int(c.split("-")[0]) for c in combos})
    g2 = sorted({int(c.split("-")[1]) for c in combos})
    g3 = sorted({int(c.split("-")[2]) for c in combos})
    probs = [_round2(p) for p in group_df["AI的中確率(%)"].tolist()]
    evs = [_round2(e) for e in group_df["期待値(EV)"].tolist()]
    notation = _first_text(group_df, "買い目表記")
    comment = _first_text(group_df, "展開予想")
    render_formation_box(title, g1, g2, g3, len(combos), sum(probs),
                         sum(evs) / len(evs) if evs else 0.0, rec_time, is_main, notation, comment)

def _first_text(df: pd.DataFrame, col: str) -> str:
    if col not in df.columns:
        return ""
    vals = [str(v).strip() for v in df[col].tolist() if str(v).strip() not in ("", "nan", "None")]
    return vals[0] if vals else ""

def render_live_formations(main_form: dict, ana_form: dict | None):
    col_m, col_a = st.columns(2)
    with col_m:
        render_formation_box("本線フォーメーション", main_form["g1"], main_form["g2"], main_form["g3"],
                             main_form["count"], main_form["sum_prob"], main_form["avg_ev"], None, True)
    with col_a:
        if ana_form:
            render_formation_box("穴目フォーメーション", ana_form["g1"], ana_form["g2"], ana_form["g3"],
                                 ana_form["count"], ana_form["sum_prob"], ana_form["avg_ev"], None, False)
        else:
            render_no_ana_box()

def boat_ball_html(boat_no: int) -> str:
    c = BOAT_COLORS.get(int(boat_no), {"bg": "#eee", "fg": "#000", "border": "#ccc"})
    return (f'<span class="boat-ball" style="background:{c["bg"]}; color:{c["fg"]}; '
            f'border:2px solid {c["border"]};">{boat_no}</span>')

def notation_line_html(notation: str) -> str:
    """'1-23-2346' / '3-156=4' / '3=4-156' / '145BOX' を、丸い艇番を横一列に並べたHTMLにする"""
    notation = str(notation).strip()
    if notation.endswith("BOX"):
        balls = "".join(boat_ball_html(int(d)) for d in notation[:-3] if d in "123456")
        return balls + '<span class="pick-sep" style="font-size:18px;">BOX</span>'
    out = []
    for ch in notation:
        if ch in "123456":
            out.append(boat_ball_html(int(ch)))
        elif ch == "-":
            out.append('<span class="pick-sep">-</span>')
        elif ch == "=":
            out.append('<span class="pick-sep">＝</span>')
    return "".join(out)

def _group_notation(df: pd.DataFrame) -> str:
    note = _first_text(df, "買い目表記")
    if note:
        return note
    combos = [str(c) for c in df["買い目"].tolist()]
    g1 = sorted({int(c.split("-")[0]) for c in combos})
    g2 = sorted({int(c.split("-")[1]) for c in combos})
    g3 = sorted({int(c.split("-")[2]) for c in combos})
    return f"{''.join(map(str, g1))}-{''.join(map(str, g2))}-{''.join(map(str, g3))}"

def _pick_row_html(label: str, color: str, df: pd.DataFrame | None, empty_text: str = "") -> str:
    mood = "sparkle" if label.startswith("狙い目") else ("fierce" if label.startswith("穴目") else "normal")
    side = (f'<div class="pick-side">{get_mascot_svg(56, mood)}'
            f'<div><span class="pick-tag" style="background:{color};">{label}</span></div></div>')
    if df is None or df.empty:
        return (f'<div class="pick-row">{side}<div class="pick-main-col">'
                f'<div class="pick-comment" style="background:#f1f5f9; color:#64748b;">{empty_text}</div>'
                f'</div></div>')
    notation = _group_notation(df)
    comment = _first_text(df, "展開予想")
    probs = [_round2(p) for p in df["AI的中確率(%)"].tolist()]
    evs = [_round2(e) for e in df["期待値(EV)"].tolist()]
    stakes = pd.to_numeric(df["投資額"], errors="coerce").fillna(100).astype(int) if "投資額" in df.columns \
        else pd.Series([100] * len(df), index=df.index)
    meta = (f'計{len(df)}点・{int(stakes.sum()):,}円 ／ 合成的中率 {sum(probs):.1f}% ／ '
            f'平均EV {(sum(evs) / len(evs) if evs else 0):.2f}')
    thick = [(str(c), int(v)) for c, v in zip(df["買い目"], stakes) if int(v) > 100]
    stake_html = ""
    if thick:
        thick.sort(key=lambda x: -x[1])
        items = "".join(f'<span class="stake-chip">{c} <b>{v:,}円</b></span>' for c, v in thick)
        stake_html = (f'<div class="stake-line"><span class="stake-title">厚め</span>{items}'
                      f'<span class="stake-rest">ほかは各100円</span></div>')
    lines = [x.strip() for x in notation.split(" / ") if x.strip()] or [notation]
    lines_html = "".join(
        f'<div class="pick-line-wrap"><span class="pick-kind">3連単</span>'
        f'<div class="pick-line" style="display:inline-flex; vertical-align:middle;">{notation_line_html(ln)}</div>'
        + (f'<span class="pick-meta" style="margin-left:6px;">{_notation_hint(ln)}</span>' if len(lines) > 1 and _notation_hint(ln) else "")
        + '</div>'
        for ln in lines
    )
    hint = _notation_hint(lines[0]) if len(lines) == 1 else ""
    comment_html = f'<div class="pick-comment">{comment}</div>' if comment else ""
    return (f'<div class="pick-row">{side}<div class="pick-main-col">{comment_html}'
            f'{lines_html}{stake_html}'
            f'<div class="pick-meta">{meta} {hint}</div>'
            f'</div></div>')

def _notation_hint(notation: str) -> str:
    """表記1行ぶんの補足（BOX・折り返しの意味）"""
    if notation.endswith("BOX"):
        return "（順番はどれでも的中）"
    if "=" in notation and "-" in notation and notation.index("=") < notation.index("-"):
        x, y = notation.split("-", 1)[0].split("=")
        return f"（1着・2着は{x}と{y}のどちらが先でも的中）"
    if "=" in notation:
        axis = notation.split("=")[1]
        return f"（{axis}号艇は2着でも3着でも的中）"
    return ""

def render_boat_info(boats: list):
    """判断材料：各艇の進入・展示タイム（順位）・チルト・外コース1着・勝率・モーター"""
    if not boats:
        return
    if any(b.get("展示前") for b in boats):
        st.markdown(
            "<div style='background:#fef2f2; border:1px solid #fecaca; color:#991b1b; border-radius:8px; "
            "padding:6px 10px; font-size:13px; font-weight:700; margin:-6px 0 8px;'>"
            "※ 展示航走の結果が出る前に確定した予想です。展示タイム・チルト・進入は予想に反映されていません。</div>",
            unsafe_allow_html=True,
        )
    # 欠場艇: ほかの艇には展示タイムがあるのに、その艇だけない → 表から外す
    scratched = []
    if not any(b.get("展示前") for b in boats) and any(b.get("展示") for b in boats):
        scratched = sorted(int(b["枠"]) for b in boats if not b.get("展示"))
        boats = [b for b in boats if b.get("展示")]
    rows = []
    for b in sorted(boats, key=lambda x: (x.get("進入") or x.get("枠") or 9)):
        tilt = b.get("チルト")
        tilt_txt = "-" if tilt is None else f"{float(tilt):+.1f}"
        if tilt is not None and float(tilt) >= 3.0:
            tilt_txt = f'<span class="info-hot">{tilt_txt}</span>'
        ex_t = b.get("展示")
        rank = b.get("展示順")
        ex_txt = "-" if not ex_t else f"{float(ex_t):.2f}（{rank}位）"
        if rank == 1:
            ex_txt = f'<span class="info-good">{ex_txt}</span>'
        cs = b.get("コース成績") or {}
        n = int(cs.get("出走") or 0)
        if n:
            c_no = int(cs.get("コース") or 0)
            w1, w3 = int(cs.get("1着") or 0), int(cs.get("3連") or 0)
            outer_txt = f"{c_no}コース 1着{w1}/{n}走（{w1 / n * 100:.0f}%）・3連対{w3 / n * 100:.0f}%"
            # そのコースの平均的な1着率の1.5倍以上なら緑
            base = {1: 0.55, 2: 0.14, 3: 0.12, 4: 0.10, 5: 0.06, 6: 0.03}.get(c_no, 0.1)
            if n >= 5 and w1 / n >= base * 1.5:
                outer_txt = f'<span class="info-good">{outer_txt}</span>'
        elif cs:
            outer_txt = f"{int(cs.get('コース') or 0)}コース 出走記録なし"
        else:
            outer_txt = "-"
        name = " ".join(str(b.get("選手", "")).replace("\u3000", " ").split())
        win = b.get("勝率")
        mot = b.get("モーター")
        rows.append(
            f"<tr><td>{b.get('進入') or '-'}</td><td>{boat_badge_html(int(b['枠']), small=True)}</td>"
            f"<td class='name'>{name}</td><td>{b.get('級', '')}</td><td>{ex_txt}</td><td>{tilt_txt}</td>"
            f"<td>{outer_txt}</td><td>{'-' if win is None else f'{float(win):.2f}'}</td>"
            f"<td>{'-' if mot is None else f'{float(mot):.1f}'}</td></tr>"
        )
    html = (
        "<div class='info-wrap'><table class='info-table'><thead><tr>"
        "<th>進入</th><th>艇</th><th>選手</th><th>級</th><th>展示タイム</th><th>チルト</th>"
        "<th>展示コースでの成績</th><th>全国勝率</th><th>モーター</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        + (f"<div style='margin:-8px 0 14px; font-weight:700; color:#475569; white-space:nowrap;'>"
           f"{''.join(boat_badge_html(b) for b in scratched)}<span style='margin-left:4px;'>欠場</span></div>"
           if scratched else "")
        + "<div style='font-size:11px; color:#64748b; margin:-10px 0 14px;'>"
        "進入は展示航走のもの。展示コースでの成績＝過去の結果で、その選手が今回の展示と同じコースから出走したときの1着回数と3連対率。"
        "緑＝展示タイム1位・そのコースの平均より1.5倍以上勝っている、赤＝チルト3度</div>"
    )
    st.markdown(html, unsafe_allow_html=True)

def render_locked_saved_picks(saved_df: pd.DataFrame, title: str = "AI予想"):
    """1枚のカードに 本線／穴目 を上下に並べ、買い目は横一列で表示する"""
    if saved_df.empty:
        return
    rec_time = str(saved_df.iloc[0]["記録日時"])
    cat_series = saved_df["区分"].astype(str).str.strip() if "区分" in saved_df.columns else pd.Series(["本線"] * len(saved_df), index=saved_df.index)
    cat_series = cat_series.replace("", "本線")

    main_df = saved_df[cat_series == "本線"]
    is_ana = cat_series.str.startswith(("穴目", "狙い目"))
    ana_df = saved_df[is_ana]
    ana_label = str(ana_df["区分"].iloc[0]) if not ana_df.empty else "穴目"

    rows = _pick_row_html("本線", "#1d4ed8", main_df)
    if not ana_df.empty:  # 穴目がないレースは本線の段だけを出す
        color = "#ca8a04" if ana_label.startswith("狙い目") else "#d97706"
        rows += _pick_row_html(ana_label, color, ana_df)
    conf = str(saved_df["信頼度"].iloc[0]).strip() if "信頼度" in saved_df.columns else ""
    if conf in ("高", "中", "低"):
        bg = {"高": "#16a34a", "中": "#d97706", "低": "#64748b"}[conf]
        title = (f'{title}<span style="display:inline-block; margin-left:8px; background:{bg}; color:#fff; '
                 f'border-radius:999px; padding:1px 10px; font-size:0.8em; vertical-align:middle; '
                 f'white-space:nowrap;">信頼度 {conf}</span>')
    html = (f'<div class="pick-card"><div class="pick-head">{title}</div>{rows}'
            f'<div class="pick-meta" style="text-align:right; padding:4px 14px 8px;">🔒 確定: {rec_time}</div></div>')
    st.markdown(html, unsafe_allow_html=True)

def style_racelist_df(df: pd.DataFrame):
    def color_boat_cell(val):
        try:
            b = int(val)
            if b in BOAT_COLORS:
                c = BOAT_COLORS[b]
                return f"background-color: {c['bg']}; color: {c['fg']}; font-weight: 800; text-align: center;"
        except Exception:
            pass
        return ""

    fmt_map = {}
    for col, spec in [
        ("全国勝率", "{:.2f}"),
        ("全国2連率", "{:.2f}"),
        ("当地勝率", "{:.2f}"),
        ("モーター2連率", "{:.2f}"),
        ("平均ST", "{:.2f}"),
        ("展示タイム", "{:.2f}"),
        ("チルト", "{:.1f}"),
        ("展示ST", "{:.2f}"),
    ]:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            fmt_map[col] = spec

    target_cols = [col for col in ["枠番", "展示進入"] if col in df.columns]
    styled = df.style.map(color_boat_cell, subset=target_cols)
    if fmt_map:
        styled = styled.format(fmt_map)
    return styled

LOG_TTL = 60  # 記録シートを読み直す間隔（秒）

@st.cache_data(ttl=LOG_TTL, show_spinner="記録を読み込み中...")
def load_logs() -> pd.DataFrame:
    return read_logs()

@st.cache_data(ttl=LOG_TTL, show_spinner=False)
def load_results() -> pd.DataFrame:
    try:
        return read_results()
    except Exception:
        return pd.DataFrame(columns=["hd", "jcd", "競艇場", "rno", "3連単", "払戻金", "記録日時"])

@st.cache_data(ttl=3600, show_spinner="保管中の古い記録を読み込み中...")
def load_archive() -> pd.DataFrame:
    try:
        return read_archive()
    except Exception:
        return pd.DataFrame()

def logs_since(from_hd: str | None) -> pd.DataFrame:
    """from_hd 以降の記録。logs シートより古い期間が必要なときだけ archive も読む"""
    need_archive = from_hd is None or logs_df.empty or from_hd < str(logs_df["hd"].min())
    df = logs_df
    if need_archive:
        arc = load_archive()
        if not arc.empty:
            df = pd.concat([arc, logs_df], ignore_index=True)
    if from_hd:
        df = df[df["hd"] >= from_hd]
    return df

@st.cache_data(ttl=LOG_TTL, show_spinner=False)
def load_race_info() -> dict:
    try:
        return read_race_info()
    except Exception:
        return {}

@st.cache_data(ttl=6 * 3600, show_spinner="番組表を読み込み中...")
def cached_daily_schedule(hd_str: str) -> list:
    try:
        return get_daily_schedule_fast(hd_str)
    except Exception:
        return []

def venue_options(hd_str: str, logs: pd.DataFrame) -> list:
    seen = {}
    for item in cached_daily_schedule(hd_str):
        seen[str(item["jcd"]).zfill(2)] = item["場名"]
    if not logs.empty:
        for j in logs.loc[logs["hd"] == hd_str, "jcd"].unique():
            seen.setdefault(str(j).zfill(2), JCD_MAP.get(str(j).zfill(2), str(j)))
    if not seen:
        seen = dict(JCD_MAP)
    return [f"{k}:{seen[k]}" for k in sorted(seen.keys())]

def _get_race_deadline_dt(hd_str: str, jcd_pad: str, rno: int, race_deadline_str: str = "") -> datetime | None:
    sched = cached_daily_schedule(hd_str)
    dl_str = ""
    for item in sched:
        if str(item.get("jcd", "")).zfill(2) == jcd_pad and int(item.get("R", 0)) == int(rno):
            dl_str = str(item.get("締切時刻", "")).strip()
            break
    if not dl_str and race_deadline_str:
        dl_str = str(race_deadline_str).strip()
    if not dl_str or ":" not in dl_str:
        return None
    try:
        hh, mm = map(int, dl_str.split(":")[:2])
        base_dt = datetime.strptime(hd_str, "%Y%m%d").replace(tzinfo=JST)
        return base_dt.replace(hour=hh, minute=mm, second=0, microsecond=0)
    except Exception:
        return None

def _next_race_no(hd_str: str, jcd_pad: str) -> int:
    """その場で次に締切を迎えるレース番号（なければ12）"""
    now = now_jst()
    for r in range(1, 13):
        dl = _get_race_deadline_dt(hd_str, jcd_pad, r)
        if dl is not None and dl >= now:
            return r
    return 12

def _formation_notation(combos: list) -> str:
    if not combos:
        return "－"
    g1 = sorted({int(c.split("-")[0]) for c in combos})
    g2 = sorted({int(c.split("-")[1]) for c in combos})
    g3 = sorted({int(c.split("-")[2]) for c in combos})
    return f"{''.join(map(str, g1))}-{''.join(map(str, g2))}-{''.join(map(str, g3))}（{len(combos)}点）"

def build_race_result_table(day_logs: pd.DataFrame, day_results: pd.DataFrame, jcd_pad: str | None) -> pd.DataFrame:
    """1日分の記録＋結果から、レースごとの結果・的中判定の表を作る（公式サイトにはアクセスしない）"""
    keys = set()
    if not day_logs.empty:
        keys |= set(zip(day_logs["jcd"], day_logs["rno"]))
    if not day_results.empty:
        keys |= set(zip(day_results["jcd"], day_results["rno"]))
    if jcd_pad:
        keys = {k for k in keys if k[0] == jcd_pad}

    res_map = {}
    if not day_results.empty:
        for _, r in day_results.iterrows():
            res_map[(r["jcd"], int(r["rno"]))] = (str(r["3連単"]), int(r["払戻金"]))

    rows = []
    for jcd_k, rno_k in sorted(keys, key=lambda k: (k[0], int(k[1]))):
        rno_k = int(rno_k)
        sub = day_logs[(day_logs["jcd"] == jcd_k) & (day_logs["rno"] == rno_k)] if not day_logs.empty else pd.DataFrame()
        combo, payout = res_map.get((jcd_k, rno_k), ("", None))
        if not combo and not sub.empty and sub["確定済"].any():
            combo = str(sub.loc[sub["確定済"], "着順結果"].iloc[0])
            hit_rows = sub[sub["的中"]]
            if not hit_rows.empty:
                r0 = hit_rows.iloc[0]
                payout = int(r0["払戻金"] * 100 // max(int(r0["投資額"]), 1))

        if sub.empty:
            main_txt, ana_txt, status, stake, ret = "予想なし", "－", "予想なし", 0, 0
        else:
            cat = sub["区分"].astype(str)
            main_sub = sub[cat == "本線"]
            main_txt = _formation_notation(main_sub["買い目"].astype(str).tolist())
            if _first_text(main_sub, "買い目表記"):
                main_txt = f"{_first_text(main_sub, '買い目表記')}（{len(main_sub)}点）"
            ana_mask = cat.str.startswith(("穴目", "狙い目"))
            ana_sub = sub[ana_mask]
            ana_txt = _formation_notation(ana_sub["買い目"].astype(str).tolist())
            if _first_text(ana_sub, "買い目表記"):
                ana_txt = f"{_first_text(ana_sub, '買い目表記')}（{len(ana_sub)}点）"
            if ana_mask.any():
                ana_txt = cat[ana_mask].iloc[0].replace("穴目", "") + " " + ana_txt
            stake = int(sub["投資額"].sum())
            ret = int(sub["払戻金"].sum())
            if not combo:
                status = "結果待ち"
            else:
                hit = sub[sub["買い目"].astype(str) == combo]
                if hit.empty:
                    status = "❌ 不的中"
                else:
                    hc = str(hit["区分"].iloc[0])
                    kind = "狙い目" if hc.startswith("狙い目") else ("穴目" if hc.startswith("穴目") else "本線")
                    status = f"🎯 {kind}的中"

        rows.append({
            "競艇場": JCD_MAP.get(jcd_k, jcd_k),
            "R": f"{rno_k}R",
            "確定3連単": combo or "未確定",
            "3連単払戻": f"{payout:,}円" if payout is not None else "-",
            "AI本線": main_txt,
            "AI穴目": ana_txt,
            "判定": status,
            "投資額": f"{stake:,}円" if stake else "-",
            "払戻額": f"{ret:,}円" if stake else "-",
        })
    return pd.DataFrame(rows)

ODDS_BINS = [0, 10, 20, 50, 100, 300, float("inf")]
ODDS_LABELS = ["10倍未満", "10〜20倍", "20〜50倍", "50〜100倍", "100〜300倍", "300倍以上"]

def prepare_analysis_df(logs: pd.DataFrame, cutoff_hd: str | None) -> pd.DataFrame:
    if logs.empty:
        return logs
    df = logs[logs["確定済"]].copy()
    if "レースタイプ" not in df.columns:
        df["レースタイプ"] = ""
    if cutoff_hd:
        df = df[df["hd"] >= cutoff_hd]
    if df.empty:
        return df
    cat = df["区分"].astype(str)
    df["本線/穴目"] = "穴目"
    df.loc[cat == "本線", "本線/穴目"] = "本線"
    df.loc[cat.str.startswith("狙い目"), "本線/穴目"] = "狙い目"
    df["穴目の展開"] = cat.str.extract(r"（(.+)）", expand=False).fillna("（記録なし）")
    df.loc[df["本線/穴目"] == "本線", "穴目の展開"] = "-"
    df["レースタイプ"] = df["レースタイプ"].replace("", "（旧形式の記録）").fillna("（旧形式の記録）")
    df["オッズ帯"] = pd.cut(df["直前オッズ"], ODDS_BINS, labels=ODDS_LABELS, right=False).astype(str)
    df["race_key"] = df["hd"] + "_" + df["jcd"] + "_" + df["rno"].astype(str)
    return df

def summarize_by(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """keys ごとの成績（的中率はレース単位：そのグループの買い目のどれかが当たったか）"""
    race = df.groupby(keys + ["race_key"], as_index=False).agg(
        点数=("買い目", "count"), 投資=("投資額", "sum"), 払戻=("払戻金", "sum"), 的中=("的中", "any"))
    g = race.groupby(keys, as_index=False).agg(
        レース数=("race_key", "count"), 平均点数=("点数", "mean"), 的中レース=("的中", "sum"),
        投資額=("投資", "sum"), 払戻額=("払戻", "sum"))
    g["的中率(%)"] = (g["的中レース"] / g["レース数"] * 100).round(1)
    g["回収率(%)"] = (g["払戻額"] / g["投資額"].where(g["投資額"] > 0) * 100).round(1).fillna(0)
    g["収支(円)"] = g["払戻額"] - g["投資額"]
    g["平均点数"] = g["平均点数"].round(1)
    return g.sort_values(keys).reset_index(drop=True)

def summarize_bets(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """1点ごとの成績（オッズ帯など、買い目1点単位で見るもの）"""
    g = df.groupby(key, as_index=False).agg(
        点数=("買い目", "count"), 的中数=("的中", "sum"), 投資額=("投資額", "sum"), 払戻額=("払戻金", "sum"))
    g["的中率(%)"] = (g["的中数"] / g["点数"] * 100).round(2)
    g["回収率(%)"] = (g["払戻額"] / g["投資額"].where(g["投資額"] > 0) * 100).round(1).fillna(0)
    g["収支(円)"] = g["払戻額"] - g["投資額"]
    if key == "オッズ帯":
        g[key] = pd.Categorical(g[key], categories=ODDS_LABELS + ["nan"], ordered=True)
        g = g.sort_values(key)
    return g.reset_index(drop=True)

def show_roi_table(df: pd.DataFrame, min_races_col: str | None = "レース数"):
    if df.empty:
        st.caption("データがありません。")
        return

    def roi_style(v):
        try:
            v = float(v)
        except Exception:
            return ""
        if v >= 100:
            return "background-color:#dcfce7; color:#166534; font-weight:800;"
        if v >= 80:
            return "background-color:#fef9c3; color:#854d0e; font-weight:700;"
        return "background-color:#fee2e2; color:#991b1b;"

    fmt = {c: "{:,}" for c in ["投資額", "払戻額", "レース数", "的中レース", "点数", "的中数"] if c in df.columns}
    fmt.update({"収支(円)": "{:+,}", "回収率(%)": "{:.1f}", "的中率(%)": "{:.1f}"})
    if "平均点数" in df.columns:
        fmt["平均点数"] = "{:.1f}"
    st.dataframe(df.style.map(roi_style, subset=["回収率(%)"]).format(fmt), width="stretch", hide_index=True)

st.title("競艇 3連単期待値AI（公式予想）")

logs_df = load_logs()
results_df = load_results()
race_info_map = load_race_info()

with st.sidebar:
    st.markdown(f"<div style='text-align:center;'>{get_mascot_svg(90)}</div>", unsafe_allow_html=True)
    st.markdown("<div style='text-align:center; font-weight:bold; color:#0284c7; margin-bottom:12px;'>AIちゃん</div>", unsafe_allow_html=True)
    if st.button("🔄 最新の記録に更新", width="stretch"):
        load_logs.clear()
        load_results.clear()
        load_race_info.clear()
        load_archive.clear()
        st.rerun()
    st.caption(f"記録は{LOG_TTL}秒ごとに自動で読み直します。")
    st.header("公式AI基準ルール（固定）")
    st.markdown(f"""
- **1・2着とも硬い:** 1着本命{BET_CONFIG['solid_first_prob']*100:.0f}%以上 かつ 2着本命{BET_CONFIG['solid_second_prob']*100:.0f}%以上 → 1-2着固定で {BET_CONFIG['pts_solid12'][0]}〜{BET_CONFIG['pts_solid12'][1]}点、穴目なし
- **1着だけ硬い:** 1着固定で本線 {BET_CONFIG['pts_solid1'][0]}〜{BET_CONFIG['pts_solid1'][1]}点、穴目なし
- **それ以外:** 本線 {BET_CONFIG['main_pts'][0]}〜{BET_CONFIG['main_pts'][1]}点 ＋ 穴目 {BET_CONFIG['ana_pts'][0]}〜{BET_CONFIG['ana_pts'][1]}点
- **穴目:** 差し・まくり・まくり差し・カドまくり・2-3攻め流れBOX・外の伸び・総合 の展開をすべて比べ、的中率×期待値が最も良い展開を採用
- **外の伸び:** チルト{BET_CONFIG['tilt_threshold']:.1f}度で{BET_CONFIG['outer_course_min']}コース以降、かつ過去に外コースから1着を取っている選手だけ。いれば本線が硬くても穴目を出す
- **狙い目:** 穴目のうち、平均EV {BET_CONFIG['nerai_min_ev']:.2f}以上・合成的中率 {BET_CONFIG['nerai_min_prob']*100:.0f}%以上・平均オッズ {BET_CONFIG['nerai_min_odds']:.0f}倍以上のもの（キラキラのAIちゃん）
- **買い方:** フォーメーション（例 1-23-234）・折り返し（例 3-156＝4、3＝4-156）・BOX を比べて最も良い形を採用。2着（1着）に複数入れた艇は必ず3着にも入れる
- **展開予想:** 買い目の下に決まり手入りのひとことを表示
- **全レース必ず予想を出します（見送りなし）**
- **賭け金:** 1点 最低{BET_CONFIG['bet_unit']}円・1レース上限{BET_CONFIG['race_budget']:,}円。直前オッズを見て、どの買い目が当たってもレース合計の{BET_CONFIG['gami_margin']:.1f}倍以上返ってくるように配分（当たりやすい買い目から優先）。予算が余れば期待値{BET_CONFIG['stake_ev_min']:.1f}以上の買い目を厚く
- **公開タイミング:** 展示航走の結果が出たらすぐ（遅くとも締切7〜8分前）
    """)
    st.caption("※AI確率はモデルの予測とオッズ（市場の見立て）を組み合わせて補正しています。")

    st.markdown("---")
    st.caption("【艇番カラー凡例】")
    legend_html = "".join([boat_badge_html(i) for i in range(1, 7)])
    st.markdown(legend_html, unsafe_allow_html=True)

def _jump_to_race(hd_j: str, jcd_j: str, rno_j: int):
    """狙い目の帯のボタン：タブ1の表示レースを切り替える"""
    st.session_state["t1_hd"] = hd_j
    opts = venue_options(hd_j, logs_df)
    st.session_state["t1_venue"] = next((o for o in opts if o.startswith(f"{jcd_j}:")), opts[0])
    st.session_state[f"t1_rno_{hd_j}_{jcd_j}"] = int(rno_j)

def _active_nerai_races() -> list[dict]:
    """今日の狙い目レースのうち、まだ締切前のもの（締切が近い順）"""
    if logs_df.empty:
        return []
    today = now_jst().strftime("%Y%m%d")
    now = now_jst()
    sub = logs_df[(logs_df["hd"] == today) & logs_df["区分"].astype(str).str.startswith("狙い目")]
    out = []
    for (jcd_n, rno_n), g in sub.groupby(["jcd", "rno"]):
        dl = _get_race_deadline_dt(today, jcd_n, int(rno_n))
        if dl is None:  # 番組表が取れないときは「記録の13分後」を締切の目安にする
            try:
                rec = datetime.strptime(str(g["記録日時"].iloc[0]), "%Y-%m-%d %H:%M:%S").replace(tzinfo=JST)
                dl = rec + pd.Timedelta(minutes=13)
            except Exception:
                continue
        if dl <= now:
            continue
        out.append({
            "hd": today, "jcd": jcd_n, "rno": int(rno_n), "deadline": dl,
            "mins": int((dl - now).total_seconds() // 60),
            "label": str(g["区分"].iloc[0]), "notation": _group_notation(g),
            "comment": _first_text(g, "展開予想"),
        })
    return sorted(out, key=lambda x: x["deadline"])

def render_nerai_banner():
    races = _active_nerai_races()
    if not races:
        return
    st.markdown(
        '<div style="display:flex; align-items:center; gap:12px; background:linear-gradient(90deg,#fef3c7,#fde68a); '
        'border:2px solid #f59e0b; border-radius:14px; padding:8px 14px; margin:4px 0 6px;">'
        f'<div style="flex-shrink:0;">{get_mascot_svg(54, "sparkle")}</div>'
        '<div style="font-size:18px; font-weight:900; color:#92400e;">✨ 狙い目のレースがあるよ！</div></div>',
        unsafe_allow_html=True,
    )
    for r in races:
        c_txt, c_btn = st.columns([5, 1])
        with c_txt:
            st.markdown(
                f'<div style="padding:6px 4px; font-size:14px;"><b>{JCD_MAP.get(r["jcd"], r["jcd"])} {r["rno"]}R</b>'
                f'（締切 {r["deadline"]:%H:%M}・<b style="color:#b45309;">あと{r["mins"]}分</b>）　'
                f'{r["label"]}'
                f'<div style="font-size:12px; color:#78350f; margin-top:2px;">{r["comment"]}</div></div>',
                unsafe_allow_html=True,
            )
        with c_btn:
            if st.button("このレースを見る", key=f"nerai_{r['jcd']}_{r['rno']}", width="stretch",
                         on_click=_jump_to_race, args=(r["hd"], r["jcd"], r["rno"])):
                st.rerun()  # 帯だけでなくページ全体を描き直して、タブ1を切り替える

# 帯だけを60秒ごとに更新（ページ全体は再読み込みしない）
if hasattr(st, "fragment"):
    @st.fragment(run_every=60)
    def _nerai_banner_fragment():
        render_nerai_banner()
    _nerai_banner_fragment()
else:
    render_nerai_banner()

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. レース買い目確認（公式ロック）",
    "2. 各場の直近締切レース",
    "3. 本日のAI回収率・成績",
    "4. 場別レース結果＆的中判定",
    "5. 場別・過去1ヶ月成績",
    "6. 買い方別の成績分析",
])

# --- タブ1：レース買い目確認（記録シートを読むだけ。選び直すと即表示） ---
with tab1:
    render_mascot("展示航走の結果を見てから確定した公式予想を表示するよ！場とレースを選ぶだけで切り替わるよ。")

    col1, col2, col3 = st.columns(3)
    with col1:
        if "t1_hd" not in st.session_state:
            st.session_state["t1_hd"] = now_jst().strftime("%Y%m%d")
        hd = st.text_input("開催日 (YYYYMMDD)", key="t1_hd")
    with col2:
        jcd_options = venue_options(hd, logs_df)
        if st.session_state.get("t1_venue") not in jcd_options:
            st.session_state["t1_venue"] = jcd_options[0]
        selected_jcd = st.selectbox("競艇場を選択", jcd_options, key="t1_venue")
        jcd = selected_jcd.split(":")[0]
    with col3:
        rno_key = f"t1_rno_{hd}_{jcd}"
        if rno_key not in st.session_state:
            st.session_state[rno_key] = _next_race_no(hd, jcd)
        rno = st.selectbox("レース番号", list(range(1, 13)), format_func=lambda r: f"{r}R", key=rno_key)

    existing_df = get_existing_prediction(hd, jcd, rno, df=logs_df)
    deadline_dt = _get_race_deadline_dt(hd, jcd, rno)
    dl_txt = f"（締切 {deadline_dt:%H:%M}）" if deadline_dt else ""

    if not existing_df.empty:
        render_locked_saved_picks(existing_df, f"{selected_jcd.split(':')[1]} {rno}R AI予想{dl_txt}")
        render_boat_info(race_info_map.get((str(hd), str(jcd).zfill(2), int(rno)), []))
    elif deadline_dt is not None and now_jst() < deadline_dt:
        st.info(f"予想を作成中です{dl_txt}。展示航走の結果が出たら公開されます（遅くとも締切7〜8分前）。公開後は左の「最新の記録に更新」を押すと表示されます。")
    else:
        st.warning(f"このレース{dl_txt}の予想記録はありません（Botが動いていなかった可能性があります）。")

# --- タブ2：本日開催の各場ごとの一番近い締切レースとその時刻 ---
with tab2:
    render_mascot("本日開催中の各場の次のレースを、締切が近い順に並べて表示するよ！")
    today_hd = now_jst().strftime("%Y%m%d")
    current_dt_t2 = now_jst()

    sched_list = cached_daily_schedule(today_hd)
    if not sched_list:
        st.info("本日のスケジュールデータを取得できませんでした。")
    else:
        sched_df = pd.DataFrame(sched_list)
        # 結果が出たレース（Botが結果を照合して results シートに書いたもの）
        done_keys = set()
        if results_df is not None and not results_df.empty:
            r_today = results_df[results_df["hd"].astype(str) == today_hd]
            done_keys = {(str(j).zfill(2), int(float(r))) for j, r in zip(r_today["jcd"], r_today["rno"])}
        venue_rows = []
        for jcd_code, group in sched_df.groupby("jcd", sort=True):
            jcd_pad = str(jcd_code).zfill(2)
            venue_name = JCD_MAP.get(jcd_pad, str(group["場名"].iloc[0]))
            upcoming = []
            for _, r_item in group.iterrows():
                r_num = int(r_item["R"])
                dl_str = str(r_item["締切時刻"]).strip()
                dl_dt = _get_race_deadline_dt(today_hd, jcd_pad, r_num, dl_str)
                if dl_dt is None:
                    continue
                # 締切を過ぎても、結果が出るまで（最大30分）は「レース中」として残す
                racing = (dl_dt < current_dt_t2 and (jcd_pad, r_num) not in done_keys
                          and current_dt_t2 - dl_dt <= timedelta(minutes=30))
                if dl_dt >= current_dt_t2 or racing:
                    upcoming.append((dl_dt, r_num, dl_str, racing))
            upcoming.sort(key=lambda x: x[0])
            if upcoming:
                next_dt, next_rno, next_dl, racing = upcoming[0]
                mins = int((next_dt - current_dt_t2).total_seconds() // 60)
                venue_rows.append({
                    "_sort": next_dt.timestamp(),
                    "競艇場": f"{jcd_pad}:{venue_name}",
                    "一番近いレース": f"{next_rno}R",
                    "締切時刻": next_dl,
                    "締切まで": "🚤 レース中" if racing else f"あと{mins}分",
                })
            else:
                venue_rows.append({
                    "_sort": float("inf"),
                    "競艇場": f"{jcd_pad}:{venue_name}",
                    "一番近いレース": "本日の開催終了",
                    "締切時刻": "-",
                    "締切まで": "-",
                })

        # 締切が近い順（開催終了の場は一番下）
        t2_df = pd.DataFrame(venue_rows).sort_values("_sort", kind="stable").drop(columns="_sort")
        st.dataframe(t2_df, width="stretch", hide_index=True)

# --- タブ3：本日のAI回収率・成績照合 ---
with tab3:
    today_hd_str = now_jst().strftime("%Y%m%d")
    render_mascot(f"本日（{today_hd_str}）の公式買い目と結果を集計して、当日の的中率・回収率を表示するよ！（結果の照合はBotが1分ごとに行っているよ）")

    conf_sel = st.radio("信頼度で絞り込む", ["全体", "高", "中", "低"], horizontal=True, key="t3_conf",
                        help="信頼度は12/10から記録しています。それより前のレースは「全体」にだけ入ります")
    t3_logs = logs_df
    if conf_sel != "全体" and not logs_df.empty and "信頼度" in logs_df.columns:
        t3_logs = logs_df[logs_df["信頼度"].astype(str) == conf_sel]
    venue_df, day_logs = get_daily_venue_stats(today_hd_str, df=t3_logs)
    if venue_df is None:
        venue_df = pd.DataFrame()

    if day_logs.empty:
        st.info("本日の公式買い目ログはまだありません。Botが予想を記録すると、ここに当日の集計が表示されます。")
    else:
        unsettled_cnt = len(day_logs[~day_logs["確定済"]][["hd", "jcd", "rno"]].drop_duplicates())
        st.caption(f"本日の記録済み総買い目数: {len(day_logs)}点（結果待ちレース数: {unsettled_cnt}レース）")

        if not venue_df.empty:
            total_races = int(venue_df["予想レース数"].sum())
            hit_races = int(venue_df["的中レース数"].sum())
            total_hit_rate = _round2(hit_races / total_races * 100) if total_races > 0 else 0.00
            total_bet = int(venue_df["総投資額"].sum())
            total_pay = int(venue_df["総払戻額"].sum())
            total_roi = _round2(total_pay / total_bet * 100) if total_bet > 0 else 0.00

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("本日の的中率", f"{total_hit_rate:.2f} %", f"{hit_races}/{total_races} R")
            m2.metric("本日の回収率", f"{total_roi:.2f} %", delta=f"{total_roi - 100.00:+.2f} %")
            m3.metric("本日の収支", f"{total_pay - total_bet:+,} 円")
            m4.metric("総投資額", f"{total_bet:,} 円")
            m5.metric("総払戻額", f"{total_pay:,} 円")

            render_today_hit_races(day_logs)

            st.subheader("本日の競艇場別 AI成績（回収率順）")

            def style_roi(val):
                if _round2(val) >= 100.00:
                    return "background-color: #dcfce7; color: #166534; font-weight: 800;"
                return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"

            styled_venue = (
                venue_df.style
                .map(style_roi, subset=["回収率(%)"])
                .format({
                    "予想レース数": "{:,}",
                    "購入総点数": "{:,}",
                    "的中レース数": "{:,}",
                    "総投資額": "{:,}",
                    "総払戻額": "{:,}",
                    "レース的中率(%)": "{:.2f}",
                    "回収率(%)": "{:.2f}",
                    "収支(円)": "{:+,}"
                })
            )
            st.dataframe(styled_venue, width="stretch", hide_index=True)
        else:
            st.info("本日の結果確定済みレースがまだありません。レース確定後に自動で的中率・回収率が反映されます。")

        with st.expander("本日の全買い目ログ履歴（的中・不的中詳細）"):
            disp_logs = day_logs.sort_values("記録日時", ascending=False).style.format({
                "AI的中確率(%)": "{:.2f}",
                "直前オッズ": "{:.2f}",
                "期待値(EV)": "{:.2f}",
                "投資額": "{:,}",
                "払戻金": "{:,}"
            })
            st.dataframe(disp_logs, width="stretch", hide_index=True)

# --- タブ4：場別レース結果＆AI的中判定（記録シートと結果シートから作るので一瞬で出る） ---
with tab4:
    render_mascot("その日のレース結果と、AIちゃんの予想が当たったかを一覧で見られるよ！")

    col4_1, col4_2 = st.columns(2)
    with col4_1:
        target_hd_tab4 = st.text_input("対象日 (YYYYMMDD)", value=now_jst().strftime("%Y%m%d"), key="tab4_hd")
    _t4_src = logs_since(str(target_hd_tab4))
    day_logs_t4 = _t4_src[_t4_src["hd"] == str(target_hd_tab4)] if not _t4_src.empty else pd.DataFrame()
    day_res_t4 = results_df[results_df["hd"] == str(target_hd_tab4)] if not results_df.empty else pd.DataFrame()
    with col4_2:
        jcds_t4 = sorted((set(day_logs_t4["jcd"]) if not day_logs_t4.empty else set())
                         | (set(day_res_t4["jcd"]) if not day_res_t4.empty else set()))
        opts_t4 = ["全場"] + [f"{j}:{JCD_MAP.get(j, j)}" for j in jcds_t4]
        selected_jcd_t4 = st.selectbox("競艇場を選択", opts_t4, index=0, key="tab4_venue_select")
    jcd_t4 = None if selected_jcd_t4 == "全場" else selected_jcd_t4.split(":")[0]

    res_df_t4 = build_race_result_table(day_logs_t4, day_res_t4, jcd_t4)
    if res_df_t4.empty:
        st.info("この日の記録はまだありません。")
    else:
        done = res_df_t4[res_df_t4["判定"].str.contains("的中")]
        n_hit = int(res_df_t4["判定"].str.startswith("🎯").sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("確定レース数", f"{len(done)} R")
        c2.metric("的中レース数", f"{n_hit} R")
        c3.metric("的中率", f"{(n_hit / len(done) * 100) if len(done) else 0:.1f} %")

        def style_hit_cell(val):
            if "🎯" in str(val):
                return "background-color: #dcfce7; color: #166534; font-weight: 800;"
            elif "❌" in str(val):
                return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
            return ""

        if jcd_t4 is None:
            res_df_view = res_df_t4
        else:
            res_df_view = res_df_t4.drop(columns=["競艇場"])
        st.dataframe(res_df_view.style.map(style_hit_cell, subset=["判定"]), width="stretch", hide_index=True,
                     height=min(38 * (len(res_df_view) + 1), 800))

# --- タブ5：場別・過去1ヶ月成績（今回は変更せず現状のまま維持） ---
with tab5:
    render_mascot("過去1ヶ月間（30日間）の競艇場別トータル的中率・回収率と、各場の毎日（日別）の的中率推移を自動更新でチェックできるよ！")

    m_venue_df, m_daily_df = get_monthly_venue_stats(days=30, df=logs_df)

    if m_venue_df.empty:
        st.info("過去1ヶ月間の確定済みレースデータがありません。")
    else:
        m_total_races = int(m_venue_df["予想レース数"].sum())
        m_hit_races = int(m_venue_df["的中レース数"].sum())
        m_hit_rate = _round2(m_hit_races / m_total_races * 100) if m_total_races > 0 else 0.00
        m_total_bet = int(m_venue_df["総投資額"].sum())
        m_total_pay = int(m_venue_df["総払戻額"].sum())
        m_roi = _round2(m_total_pay / m_total_bet * 100) if m_total_bet > 0 else 0.00

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("過去1ヶ月 全場的中率", f"{m_hit_rate:.2f} %", f"{m_hit_races}/{m_total_races} R")
        c2.metric("過去1ヶ月 全場回収率", f"{m_roi:.2f} %", delta=f"{m_roi - 100.00:+.2f} %")
        c3.metric("過去1ヶ月 トータル収支", f"{m_total_pay - m_total_bet:+,} 円")
        c4.metric("過去1ヶ月 総投資額", f"{m_total_bet:,} 円")

        st.subheader("競艇場別 過去1ヶ月トータル成績一覧")

        def style_roi_t5(val):
            if _round2(val) >= 100.00:
                return "background-color: #dcfce7; color: #166534; font-weight: 800;"
            return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"

        styled_m_venue = (
            m_venue_df.style
            .map(style_roi_t5, subset=["回収率(%)"])
            .format({
                "予想レース数": "{:,}",
                "購入総点数": "{:,}",
                "的中レース数": "{:,}",
                "総投資額": "{:,}",
                "総払戻額": "{:,}",
                "レース的中率(%)": "{:.2f}",
                "回収率(%)": "{:.2f}",
                "収支(円)": "{:+,}"
            })
        )
        st.dataframe(styled_m_venue, width="stretch", hide_index=True)

        st.markdown("---")
        st.subheader("詳細：競艇場ごとの日別（毎日）的中率・回収率推移")
        venue_choices = ["全場まとめ"] + m_venue_df["競艇場"].tolist()
        sel_v = st.selectbox("詳細を見る競艇場を選択", venue_choices, key="t5_venue_select")

        if sel_v == "全場まとめ":
            detail_df = m_daily_df.copy()
        else:
            detail_df = m_daily_df[m_daily_df["競艇場"] == sel_v].copy()

        if detail_df.empty:
            st.info("該当する日別データがありません。")
        else:
            detail_df["開催日"] = detail_df["hd"].apply(
                lambda x: f"{str(x)[:4]}-{str(x)[4:6]}-{str(x)[6:8]}" if len(str(x)) == 8 else str(x)
            )
            cols_order = ["開催日", "競艇場", "予想レース数", "購入総点数", "的中レース数", "レース的中率(%)", "回収率(%)", "総投資額", "総払戻額", "収支(円)"]
            detail_df = detail_df[cols_order]

            styled_detail = (
                detail_df.style
                .map(style_roi_t5, subset=["回収率(%)"])
                .format({
                    "予想レース数": "{:,}",
                    "購入総点数": "{:,}",
                    "的中レース数": "{:,}",
                    "レース的中率(%)": "{:.2f}",
                    "回収率(%)": "{:.2f}",
                    "総投資額": "{:,}",
                    "総払戻額": "{:,}",
                    "収支(円)": "{:+,}"
                })
            )
            st.dataframe(styled_detail, width="stretch", hide_index=True)

# --- タブ6：買い方別の成績分析 ---
with tab6:
    render_mascot("どの買い方が勝っていて、どれが負けているかを集計するよ！設定を見直すときの参考にしてね。")
    period = st.radio("集計期間", ["今日", "直近7日", "直近30日", "全期間"], index=2, horizontal=True, key="t6_period")
    days_map = {"今日": 0, "直近7日": 6, "直近30日": 29, "全期間": None}
    nd = days_map[period]
    cutoff = None if nd is None else (now_jst() - pd.Timedelta(days=nd)).strftime("%Y%m%d")
    adf = prepare_analysis_df(logs_since(cutoff), cutoff)

    if adf.empty:
        st.info("この期間の確定済みの記録がありません。")
    else:
        n_races = adf["race_key"].nunique()
        total_bet = int(adf["投資額"].sum())
        total_pay = int(adf["払戻金"].sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("集計レース数", f"{n_races:,} R")
        c2.metric("的中率（レース）", f"{adf.groupby('race_key')['的中'].any().mean() * 100:.1f} %")
        c3.metric("回収率", f"{(total_pay / total_bet * 100) if total_bet else 0:.1f} %")
        c4.metric("収支", f"{total_pay - total_bet:+,} 円")
        if n_races < 300:
            st.caption(f"⚠️ まだ {n_races} レース分しかないので、数字はかなりぶれます。各行100レース以上たまってから判断するのがおすすめです。")

        st.subheader("① 本線・穴目・狙い目")
        show_roi_table(summarize_by(adf, ["本線/穴目"]))

        st.subheader("② レースのタイプ別")
        st.caption("1・2着鉄板／1着鉄板／通常 の判定ごと。基準（solid_first_prob・solid_second_prob）や点数の見直しに使います。")
        show_roi_table(summarize_by(adf, ["レースタイプ", "本線/穴目"]))

        st.subheader("③ 穴目の展開別")
        st.caption("差し・まくり・まくり差し・カドまくり・攻め流れBOX・外の伸び・総合 のどれが当たっているか。")
        show_roi_table(summarize_by(adf[adf["本線/穴目"] != "本線"], ["本線/穴目", "穴目の展開"]))

        st.subheader("④ オッズ帯別（本線の買い目1点ごと）")
        st.caption("どの配当帯の買い目が利益を出しているか。オッズは予想を確定したとき（締切7〜8分前）のもの。"
                   "過去3,350レースの検証では、20倍以下は回収率75%前後、20〜300倍は93〜96%だった。"
                   "下の（参考）の行は、その帯だけを買っていた場合の成績。")
        main_bets = adf[adf["本線/穴目"] == "本線"]
        band_tbl = summarize_bets(main_bets, "オッズ帯")
        extra = []
        for label, m in [("（参考）20〜300倍だけ", (main_bets["直前オッズ"] >= 20) & (main_bets["直前オッズ"] < 300)),
                         ("（参考）20倍以上すべて", main_bets["直前オッズ"] >= 20),
                         ("（参考）本線すべて", main_bets["直前オッズ"].notna())]:
            sub = main_bets[m]
            if sub.empty:
                continue
            inv, pay = int(sub["投資額"].sum()), int(sub["払戻金"].sum())
            extra.append({"オッズ帯": label, "点数": len(sub), "的中数": int(sub["的中"].sum()), "投資額": inv,
                          "払戻額": pay, "的中率(%)": round(sub["的中"].mean() * 100, 2),
                          "回収率(%)": round(pay / inv * 100, 1) if inv else 0.0, "収支(円)": pay - inv})
        if extra:
            band_tbl["オッズ帯"] = band_tbl["オッズ帯"].astype(str)
            band_tbl = pd.concat([band_tbl, pd.DataFrame(extra)], ignore_index=True)
        show_roi_table(band_tbl, None)

        st.subheader("⑤ 本線の点数別")
        st.caption("本線を何点で買ったレースの成績が良いか。")
        main_pts = (adf[adf["本線/穴目"] == "本線"].groupby("race_key")["買い目"].count().rename("本線の点数(点)"))
        adf2 = adf.merge(main_pts, left_on="race_key", right_index=True, how="left")
        adf2 = adf2[adf2["本線/穴目"] == "本線"]
        adf2["本線の点数(点)"] = adf2["本線の点数(点)"].astype(int)
        show_roi_table(summarize_by(adf2, ["本線の点数(点)"]))
