import os
import re
import pickle
import time
import traceback
from itertools import combinations
from datetime import datetime
from zoneinfo import ZoneInfo
import streamlit as st
import pandas as pd
from scraper import JCD_MAP, get_racelist, get_beforeinfo, get_odds3t
from train import MODEL_PKL, FEATURE_COLS, build_features, get_daily_schedule_fast
from logger import (
    get_existing_prediction,
    get_race_result,
    settle_results,
    get_daily_venue_stats,
    get_monthly_venue_stats,
)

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

st.set_page_config(page_title="競艇3連単期待値AI（公式フォーメーション予想）", layout="wide")

# ==========================================
# 公式AI予想パラメータ（全ユーザー共通・完全固定）
# ==========================================
OFFICIAL_CONFIG = {
    "main_pts_min": 4,
    "main_pts_max": 8,
    "ana_pts_min": 4,
    "ana_pts_max": 8,
    "ana_min_ev": 1.10,
    "bet_unit": 100
}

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

def get_mascot_svg(size: int = 72) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg">'
        '<circle cx="60" cy="60" r="56" fill="#0284c7"/>'
        '<circle cx="60" cy="60" r="50" fill="#38bdf8"/>'
        '<ellipse cx="60" cy="78" rx="30" ry="28" fill="#1e293b"/>'
        '<ellipse cx="60" cy="80" rx="20" ry="22" fill="#ffffff"/>'
        '<path d="M36 68 Q60 76 84 68 L80 94 Q60 100 40 94 Z" fill="#e60012"/>'
        '<rect x="57" y="70" width="6" height="26" fill="#fff100"/>'
        '<circle cx="60" cy="44" r="24" fill="#1e293b"/>'
        '<path d="M35 42 A25 25 0 0 1 85 42 Z" fill="#ffffff" stroke="#0068b7" stroke-width="3"/>'
        '<rect x="38" y="34" width="19" height="12" rx="4" fill="#fef08a" stroke="#0f172a" stroke-width="2.5"/>'
        '<rect x="63" y="34" width="19" height="12" rx="4" fill="#fef08a" stroke="#0f172a" stroke-width="2.5"/>'
        '<line x1="57" y1="40" x2="63" y2="40" stroke="#0f172a" stroke-width="3"/>'
        '<circle cx="48" cy="40" r="3" fill="#0f172a"/>'
        '<circle cx="72" cy="40" r="3" fill="#0f172a"/>'
        '<circle cx="49" cy="39" r="1" fill="#ffffff"/>'
        '<circle cx="73" cy="39" r="1" fill="#ffffff"/>'
        '<polygon points="53,49 67,49 60,57" fill="#f59e0b"/>'
        '<ellipse cx="28" cy="72" rx="7" ry="14" transform="rotate(-25 28 72)" fill="#1e293b"/>'
        '<ellipse cx="92" cy="66" rx="7" ry="14" transform="rotate(35 92 66)" fill="#1e293b"/>'
        '</svg>'
    )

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

    is_hit = df["_payout"] > 0
    if "的中" in df.columns:
        hit_flag = df["的中"].astype(str).str.lower().isin(["true", "1", "yes", "的中", "hit"])
        is_hit = is_hit | hit_flag

    hit_df = df[is_hit].copy()
    if hit_df.empty:
        st.caption("本日の的中レースはまだありません。")
        return

    hit_df["_race_label"] = hit_df["_rno_num"].apply(lambda n: f"{n}R" if n > 0 else "-")
    hit_df["_combo"] = hit_df[combo_col].astype(str).str.strip()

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
        combo_badges = render_combo_badges_html(r["_hit_combos"])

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

def expand_formation(g1: list, g2: list, g3: list) -> list:
    combos = []
    for a in g1:
        for b in g2:
            if b == a:
                continue
            for c in g3:
                if c == a or c == b:
                    continue
                combo = f"{int(a)}-{int(b)}-{int(c)}"
                if combo not in combos:
                    combos.append(combo)
    return combos

def _build_combos_df(combos: list, ev_df: pd.DataFrame, category: str) -> pd.DataFrame:
    ev_map = {str(r["買い目"]): r for _, r in ev_df.iterrows()}
    rows = []
    for combo in combos:
        combo_str = str(combo)
        if combo_str in ev_map:
            r = ev_map[combo_str]
            rows.append({
                "買い目": combo_str,
                "区分": category,
                "AI的中確率(%)": _round2(r["AI的中確率(%)"]),
                "直前オッズ": _round2(r["直前オッズ"]),
                "期待値(EV)": _round2(r["期待値(EV)"]),
                "1着AI確率(%)": _round2(r["1着AI確率(%)"]),
            })
        else:
            c1 = int(float(combo_str.split("-")[0]))
            sub_1st = ev_df[ev_df["買い目"].str.startswith(f"{c1}-")] if not ev_df.empty else pd.DataFrame()
            p1_val = _round2(sub_1st["1着AI確率(%)"].max()) if not sub_1st.empty else 0.00
            rows.append({
                "買い目": combo_str,
                "区分": category,
                "AI的中確率(%)": 0.00,
                "直前オッズ": 0.00,
                "期待値(EV)": 0.00,
                "1着AI確率(%)": p1_val,
            })
    return pd.DataFrame(rows)

def build_best_formation(
    ev_df: pd.DataFrame,
    min_pts: int,
    max_pts: int,
    exclude_combos: set = None,
    exclude_1st_boats: set = None,
    mode: str = "main",
    main_sum_prob: float = 0.00,
    ana_min_ev: float = 1.10
) -> dict:
    if exclude_combos is None:
        exclude_combos = set()
    if exclude_1st_boats is None:
        exclude_1st_boats = set()

    if ev_df is None or ev_df.empty:
        return None

    base_df = ev_df.copy()
    lookup = {
        str(r["買い目"]): {
            "prob": _round2(r["AI的中確率(%)"]) / 100.0,
            "odds": _round2(r["直前オッズ"]),
            "ev": _round2(r["期待値(EV)"]),
        }
        for _, r in base_df.iterrows()
    }

    boat_1st_score = (
        base_df.groupby(base_df["買い目"].str.split("-").str[0].apply(lambda x: int(float(x))))["1着AI確率(%)"]
        .max()
        .sort_values(ascending=False)
    )
    all_1st_boats = [int(x) for x in boat_1st_score.index.tolist()]

    has_positive_odds = (base_df["直前オッズ"] > 0).any()

    if mode == "main":
        cand_1 = all_1st_boats[:2]
        scored_df = base_df[~base_df["買い目"].isin(exclude_combos)].copy()
        if has_positive_odds:
            scored_df["score"] = scored_df["AI的中確率(%)"] * (scored_df["期待値(EV)"].clip(lower=0.01) ** 0.25)
        else:
            scored_df["score"] = scored_df["AI的中確率(%)"]
    else:
        if not has_positive_odds:
            return None
        alt_1st = [b for b in all_1st_boats if b not in exclude_1st_boats][:3]
        cand_1 = alt_1st if alt_1st else all_1st_boats[:3]
        scored_df = base_df[~base_df["買い目"].isin(exclude_combos)].copy()
        if alt_1st:
            alt_df = scored_df[scored_df["買い目"].str.split("-").str[0].apply(lambda x: int(float(x))).isin(alt_1st)]
            if len(alt_df) >= min_pts:
                scored_df = alt_df.copy()
        scored_df["score"] = (scored_df["AI的中確率(%)"] ** 0.5) * (scored_df["期待値(EV)"].clip(lower=0.0) ** 1.2)

    if scored_df.empty:
        return None

    top_rows = scored_df.sort_values("score", ascending=False).head(30)
    cand_2_base = {int(float(x.split("-")[1])) for x in top_rows["買い目"]}
    cand_3_base = {int(float(x.split("-")[2])) for x in top_rows["買い目"]}

    best_candidate = None
    best_total_score = -1.0

    # 1着が複数艇（len(g1) >= 2）のときのみ g1 ⊆ g2 を適用し、1着1艇のときは無効。g2 ⊆ g3 は常に有効。
    for r1 in range(1, min(3, len(cand_1) + 1)):
        for g1 in combinations(cand_1, r1):
            g1_set = set(g1)
            cand_2 = sorted(cand_2_base | g1_set)[:5] if len(g1_set) >= 2 else sorted(cand_2_base)[:5]
            for cnt2 in range(1, min(5, len(cand_2) + 1)):
                for g2 in combinations(cand_2, cnt2):
                    g2_set = set(g2)
                    if len(g1_set) >= 2 and not g1_set.issubset(g2_set):
                        continue
                    cand_3 = sorted(cand_3_base | g2_set)[:6]
                    for r3 in range(2, min(7, len(cand_3) + 1)):
                        for g3 in combinations(cand_3, r3):
                            g3_set = set(g3)
                            if not g2_set.issubset(g3_set):
                                continue
                            combos = expand_formation(list(g1), list(g2), list(g3))
                            if not (min_pts <= len(combos) <= max_pts):
                                continue
                            if any(c in exclude_combos or c not in lookup for c in combos):
                                continue

                            probs = [lookup[c]["prob"] for c in combos]
                            evs = [lookup[c]["ev"] for c in combos]
                            odds_list = [lookup[c]["odds"] for c in combos if lookup[c]["odds"] > 0]

                            sum_prob = sum(probs)
                            avg_ev = sum(evs) / len(evs)
                            if mode == "main":
                                obj = sum_prob * (max(avg_ev, 0.01) ** 0.2) if has_positive_odds else sum_prob
                            else:
                                obj = (sum_prob ** 0.6) * (max(avg_ev, 0.0) ** 1.2)

                            if obj > best_total_score:
                                best_total_score = obj
                                best_candidate = {
                                    "g1": sorted(list(g1)),
                                    "g2": sorted(list(g2)),
                                    "g3": sorted(list(g3)),
                                    "combos": combos,
                                    "count": len(combos),
                                    "sum_prob": _round2(sum_prob * 100),
                                    "avg_ev": _round2(avg_ev),
                                    "min_odds": _round2(min(odds_list)) if odds_list else 0.00,
                                    "max_odds": _round2(max(odds_list)) if odds_list else 0.00,
                                }

    if best_candidate is None:
        if mode == "ana":
            return None
        ranked_combos = [
            str(c) for c in scored_df.sort_values("score", ascending=False)["買い目"].tolist()
            if str(c) not in exclude_combos and str(c) in lookup
        ]
        target_cnt = min(max_pts, max(min_pts, len(ranked_combos)))
        combos = ranked_combos[:target_cnt]
        if not combos:
            return None

        probs = [lookup[c]["prob"] for c in combos]
        evs = [lookup[c]["ev"] for c in combos]
        odds_list = [lookup[c]["odds"] for c in combos if lookup[c]["odds"] > 0]
        g1_fb = sorted(list({int(float(c.split("-")[0])) for c in combos}))
        g2_raw = {int(float(c.split("-")[1])) for c in combos}
        g2_fb = sorted(g2_raw | set(g1_fb)) if len(g1_fb) >= 2 else sorted(g2_raw)
        g3_fb = sorted({int(float(c.split("-")[2])) for c in combos} | set(g2_fb))
        best_candidate = {
            "g1": g1_fb,
            "g2": g2_fb,
            "g3": g3_fb,
            "combos": combos,
            "count": len(combos),
            "sum_prob": _round2(sum(probs) * 100),
            "avg_ev": _round2(sum(evs) / len(evs)),
            "min_odds": _round2(min(odds_list)) if odds_list else 0.00,
            "max_odds": _round2(max(odds_list)) if odds_list else 0.00,
        }

    if mode == "ana" and best_candidate is not None:
        if best_candidate["avg_ev"] < ana_min_ev or (main_sum_prob >= 55.0 and best_candidate["avg_ev"] < 1.30):
            return None

    return best_candidate

def generate_official_formations(ev_df: pd.DataFrame) -> tuple[dict, dict]:
    cfg = OFFICIAL_CONFIG
    main_form = build_best_formation(
        ev_df,
        min_pts=cfg["main_pts_min"],
        max_pts=cfg["main_pts_max"],
        mode="main"
    )
    ana_form = build_best_formation(
        ev_df,
        min_pts=cfg["ana_pts_min"],
        max_pts=cfg["ana_pts_max"],
        exclude_combos=set(main_form["combos"]) if main_form else set(),
        exclude_1st_boats=set(main_form["g1"]) if main_form and len(main_form["g1"]) == 1 else set(),
        mode="ana",
        main_sum_prob=main_form["sum_prob"] if main_form else 0.00,
        ana_min_ev=cfg["ana_min_ev"]
    )
    return main_form, ana_form

def render_formation_panel(title: str, form_data: dict, ev_df: pd.DataFrame, is_main: bool = True) -> pd.DataFrame:
    box_cls = "form-main" if is_main else "form-ana"
    tag_color = "#1d4ed8" if is_main else "#b45309"
    category = "本線" if is_main else "狙い目"

    combos = list(form_data["combos"])
    sub_df = _build_combos_df(combos, ev_df, category)

    b1_html = "".join([boat_badge_html(b) for b in form_data["g1"]])
    b2_html = "".join([boat_badge_html(b) for b in form_data["g2"]])
    b3_html = "".join([boat_badge_html(b) for b in form_data["g3"]])

    notation = f"{''.join(map(str, form_data['g1']))} - {''.join(map(str, form_data['g2']))} - {''.join(map(str, form_data['g3']))}"

    panel_html = (
        f'<div class="form-box {box_cls}">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">'
        f'<div style="font-size:18px; font-weight:900; color:{tag_color};">{title} 【{notation}】（計 {len(combos)}点）</div>'
        f'<div style="font-size:13px; font-weight:700; color:#334155;">'
        f'合成的中率: <b>{_round2(form_data["sum_prob"]):.2f}%</b> ／ 平均EV: <b>{_round2(form_data["avg_ev"]):.2f}</b>'
        f'</div></div>'
        f'<div class="form-row"><div class="form-label">1着</div><div>{b1_html}</div></div>'
        f'<div class="form-row"><div class="form-label">2着</div><div>{b2_html}</div></div>'
        f'<div class="form-row"><div class="form-label">3着</div><div>{b3_html}</div></div>'
        f'</div>'
    )
    st.markdown(panel_html, unsafe_allow_html=True)
    return sub_df

def _render_single_locked_group(title: str, group_df: pd.DataFrame, rec_time: str, is_main: bool = True):
    box_cls = "form-main" if is_main else "form-ana"
    tag_color = "#1d4ed8" if is_main else "#b45309"

    combos = [str(c) for c in group_df["買い目"].tolist()]
    g1 = sorted(list({int(float(c.split("-")[0])) for c in combos}))
    g2 = sorted(list({int(float(c.split("-")[1])) for c in combos}))
    g3 = sorted(list({int(float(c.split("-")[2])) for c in combos}))
    b1_html = "".join([boat_badge_html(b) for b in g1])
    b2_html = "".join([boat_badge_html(b) for b in g2])
    b3_html = "".join([boat_badge_html(b) for b in g3])

    probs = [_round2(p) / 100.0 for p in group_df["AI的中確率(%)"].tolist()]
    evs = [_round2(e) for e in group_df["期待値(EV)"].tolist()]

    sum_prob = _round2(sum(probs) * 100)
    avg_ev = _round2(sum(evs) / len(evs)) if evs else 0.00
    notation = f"{''.join(map(str, g1))} - {''.join(map(str, g2))} - {''.join(map(str, g3))}"

    panel_html = (
        f'<div class="form-box {box_cls}">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">'
        f'<div style="font-size:18px; font-weight:900; color:{tag_color};">🔒 {title} 【{notation}】（計 {len(combos)}点）</div>'
        f'<div style="font-size:12px; font-weight:700; color:#334155;">'
        f'合成的中率: <b>{sum_prob:.2f}%</b> ／ 平均EV: <b>{avg_ev:.2f}</b> ／ <span class="nowrap-meta">確定: <b>{rec_time}</b></span>'
        f'</div></div>'
        f'<div class="form-row"><div class="form-label">1着</div><div>{b1_html}</div></div>'
        f'<div class="form-row"><div class="form-label">2着</div><div>{b2_html}</div></div>'
        f'<div class="form-row"><div class="form-label">3着</div><div>{b3_html}</div></div>'
        f'</div>'
    )
    st.markdown(panel_html, unsafe_allow_html=True)

def render_locked_saved_picks(saved_df: pd.DataFrame):
    if saved_df.empty:
        return
    rec_time = str(saved_df.iloc[0]["記録日時"])
    cat_series = saved_df["区分"].astype(str).str.strip() if "区分" in saved_df.columns else pd.Series(["本線"] * len(saved_df), index=saved_df.index)
    cat_series = cat_series.replace("", "本線")

    main_df = saved_df[cat_series == "本線"]
    ana_df = saved_df[cat_series.isin(["狙い目", "穴目"])]

    if not main_df.empty and not ana_df.empty:
        col_m, col_a = st.columns(2)
        with col_m:
            _render_single_locked_group("本線フォーメーション（確定ロック）", main_df, rec_time, is_main=True)
        with col_a:
            _render_single_locked_group("狙い目フォーメーション（確定ロック）", ana_df, rec_time, is_main=False)
    elif not main_df.empty:
        _render_single_locked_group("本線フォーメーション（確定ロック）", main_df, rec_time, is_main=True)
    elif not ana_df.empty:
        _render_single_locked_group("狙い目フォーメーション（確定ロック）", ana_df, rec_time, is_main=False)
    else:
        _render_single_locked_group("公式確定買い目（確定ロック）", saved_df, rec_time, is_main=True)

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

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PKL):
        return None
    with open(MODEL_PKL, "rb") as f:
        return pickle.load(f)

@st.cache_data(ttl=300, show_spinner=False)
def cached_active_venues(hd_str: str) -> list:
    sched = get_daily_schedule_fast(hd_str)
    if not sched:
        return [f"{k}:{v}" for k, v in JCD_MAP.items()]
    seen = {}
    for item in sched:
        seen[item["jcd"]] = item["場名"]
    return [f"{k}:{seen[k]}" for k in sorted(seen.keys())]

@st.cache_data(ttl=300, show_spinner=False)
def cached_daily_schedule(hd_str: str) -> list:
    return get_daily_schedule_fast(hd_str)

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

def predict_trifecta_ev(model_bundle, race_boats: pd.DataFrame, before_info: dict, odds_map: dict, jcd: str) -> pd.DataFrame:
    feat_df = build_features(race_boats, before_info, jcd)
    X = feat_df[FEATURE_COLS]

    models = model_bundle["models"]
    p1_raw = models["top1"].predict_proba(X)[:, 1]
    p2_raw = models["top2"].predict_proba(X)[:, 1]
    p3_raw = models["top3"].predict_proba(X)[:, 1]

    p1 = p1_raw / p1_raw.sum()
    p2 = p2_raw / p2_raw.sum()
    p3 = p3_raw / p3_raw.sum()

    boats = [int(b) for b in feat_df["枠番"].tolist()]
    prob_1 = dict(zip(boats, p1))
    prob_2 = dict(zip(boats, p2))
    prob_3 = dict(zip(boats, p3))

    rows = []
    for first in boats:
        rem2 = [b for b in boats if b != first]
        denom2 = sum(prob_2[b] for b in rem2)
        if denom2 <= 0:
            continue
        for second in rem2:
            p_sec_given_1st = prob_2[second] / denom2
            rem3 = [b for b in rem2 if b != second]
            denom3 = sum(prob_3[b] for b in rem3)
            if denom3 <= 0:
                continue
            for third in rem3:
                p_thd_given_12 = prob_3[third] / denom3
                combo_prob = prob_1[first] * p_sec_given_1st * p_thd_given_12
                combo_str = f"{first}-{second}-{third}"
                odd = _round2(odds_map.get(combo_str, 0.0))
                ev = _round2(combo_prob * odd) if odd > 0 else 0.00

                rows.append({
                    "買い目": combo_str,
                    "AI的中確率(%)": _round2(combo_prob * 100),
                    "直前オッズ": odd,
                    "期待値(EV)": ev,
                    "1着AI確率(%)": _round2(prob_1[first] * 100)
                })

    res_df = pd.DataFrame(rows)
    return res_df.sort_values("期待値(EV)", ascending=False).reset_index(drop=True)

st.title("競艇 3連単期待値AI（公式フォーメーション予想）")

model_bundle = load_model()
if model_bundle is None:
    render_mascot("まだ学習済みモデル（kyotei_lgb_model.pkl）が見つからないよ！先に <code>python train.py</code> を完了させてね！")
    st.stop()

with st.sidebar:
    st.markdown(f"<div style='text-align:center;'>{get_mascot_svg(90)}</div>", unsafe_allow_html=True)
    st.markdown("<div style='text-align:center; font-weight:bold; color:#0284c7; margin-bottom:12px;'>AIちゃん</div>", unsafe_allow_html=True)
    st.header("公式AI基準ルール（固定）")
    st.markdown(f"""
- **本線フォーメーション:** {OFFICIAL_CONFIG['main_pts_min']}〜{OFFICIAL_CONFIG['main_pts_max']}点（AI確率最重視・王道展開）
- **狙い目フォーメーション:** {OFFICIAL_CONFIG['ana_pts_min']}〜{OFFICIAL_CONFIG['ana_pts_max']}点（別展開・妙味重視）
- **狙い目採用基準:** 平均EV {OFFICIAL_CONFIG['ana_min_ev']:.2f}以上
- **1点あたり投資額:** {OFFICIAL_CONFIG['bet_unit']}円
- **公開タイミング:** 締切10分前以降に確定表示
    """)
    st.caption("※オッズ帯による足切りをなくし、王道展開（本線）と別展開（狙い目）の2軸で一貫判定します。")

    st.markdown("---")
    st.caption("【艇番カラー凡例】")
    legend_html = "".join([boat_badge_html(i) for i in range(1, 7)])
    st.markdown(legend_html, unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. レース買い目確認（公式ロック）",
    "2. 各場の直近締切レース",
    "3. 本日のAI回収率・成績",
    "4. 場別レース結果＆的中判定",
    "5. 場別・過去1ヶ月成績"
])

# --- タブ1：レース買い目確認（裏作成ログの呼び出し中心・10分前までは「予想を作成中です」） ---
with tab1:
    render_mascot("締切10分前までに裏で作成された公式予想を表示するよ！10分より前は「予想を作成中です」と案内するね。")

    col1, col2, col3 = st.columns(3)
    with col1:
        hd = st.text_input("開催日 (YYYYMMDD)", value=now_jst().strftime("%Y%m%d"))
    with col2:
        jcd_options = cached_active_venues(hd)
        selected_jcd = st.selectbox("競艇場を選択（開催場のみ）", jcd_options, index=0)
        jcd = selected_jcd.split(":")[0]
    with col3:
        rno = st.slider("レース番号 (R)", 1, 12, 12)

    if st.button("公式フォーメーション予想を表示する", type="primary"):
        existing_df = get_existing_prediction(hd, jcd, rno)

        if not existing_df.empty:
            render_mascot("このレースの公式買い目だよ！本線と狙い目を分けて表示するね。")
            render_locked_saved_picks(existing_df)
        else:
            current_dt = now_jst()
            deadline_dt = _get_race_deadline_dt(hd, jcd, rno, "")
            if deadline_dt is not None:
                rem_minutes = (deadline_dt - current_dt).total_seconds() / 60.0
                if rem_minutes > 10.0:
                    st.info("予想を作成中です")
                    st.stop()

            with st.spinner("保存済みログがないためレース情報から算出中..."):
                try:
                    race = get_racelist(hd, jcd, rno)
                    if race["boats"].empty:
                        st.warning("レースデータが見つかりませんでした。")
                    else:
                        if deadline_dt is None:
                            deadline_dt_fallback = _get_race_deadline_dt(hd, jcd, rno, race.get("deadline", ""))
                            if deadline_dt_fallback is not None:
                                rem_minutes = (deadline_dt_fallback - current_dt).total_seconds() / 60.0
                                if rem_minutes > 10.0:
                                    st.info("予想を作成中です")
                                    st.stop()

                        before = get_beforeinfo(hd, jcd, rno)
                        odds = get_odds3t(hd, jcd, rno)

                        ev_df = predict_trifecta_ev(model_bundle, race["boats"], before, odds or {}, jcd)
                        main_form, ana_form = generate_official_formations(ev_df)

                        if main_form:
                            if ana_form:
                                total_pts = main_form["count"] + ana_form["count"]
                                render_mascot(
                                    f"王道展開の本線 <b>{main_form['count']}点</b> ＋ 別展開の狙い目 <b>{ana_form['count']}点</b>（合計 {total_pts}点）だよ！"
                                )
                                col_m, col_a = st.columns(2)
                                with col_m:
                                    render_formation_panel("本線フォーメーション", main_form, ev_df, is_main=True)
                                with col_a:
                                    render_formation_panel("狙い目フォーメーション", ana_form, ev_df, is_main=False)
                            else:
                                render_mascot(
                                    f"本線決着が濃厚！別展開に期待値基準を満たす買い目がないから<b>【本線 {main_form['count']}点のみ】</b>で勝負するよ！"
                                )
                                col_m, col_a = st.columns(2)
                                with col_m:
                                    render_formation_panel("本線フォーメーション", main_form, ev_df, is_main=True)
                                with col_a:
                                    st.markdown(
                                        '<div class="form-box form-skip">'
                                        '<div style="font-size:18px; font-weight:900; margin-bottom:8px;">狙い目フォーメーション 【見送り】</div>'
                                        '<div style="font-size:14px;">別展開の買い目に期待値基準を満たす組み合わせがないため、無駄打ち防止のため狙い目は出しません。</div>'
                                        '</div>',
                                        unsafe_allow_html=True
                                    )
                        else:
                            st.warning("フォーメーションを算出できませんでした。")
                except st.stop:
                    raise
                except Exception as e:
                    st.error(f"エラー: {e}")
                    st.code(traceback.format_exc())

# --- タブ2：本日開催の各場ごとの一番近い締切レースとその時刻 ---
with tab2:
    render_mascot("本日開催中の各場について、一番近い締切レースと締切時刻を一覧表示するよ！")
    today_hd = now_jst().strftime("%Y%m%d")
    current_dt_t2 = now_jst()

    sched_list = cached_daily_schedule(today_hd)
    if not sched_list:
        st.info("本日のスケジュールデータを取得できませんでした。")
    else:
        sched_df = pd.DataFrame(sched_list)
        venue_rows = []
        for jcd_code, group in sched_df.groupby("jcd", sort=True):
            jcd_pad = str(jcd_code).zfill(2)
            venue_name = JCD_MAP.get(jcd_pad, str(group["場名"].iloc[0]))
            upcoming = []
            for _, r_item in group.iterrows():
                r_num = int(r_item["R"])
                dl_str = str(r_item["締切時刻"]).strip()
                dl_dt = _get_race_deadline_dt(today_hd, jcd_pad, r_num, dl_str)
                if dl_dt is not None and dl_dt >= current_dt_t2:
                    upcoming.append((dl_dt, r_num, dl_str))
            upcoming.sort(key=lambda x: x[0])
            if upcoming:
                _, next_rno, next_dl = upcoming[0]
                venue_rows.append({
                    "競艇場": f"{jcd_pad}:{venue_name}",
                    "一番近いレース": f"{next_rno}R",
                    "締切時刻": next_dl
                })
            else:
                venue_rows.append({
                    "競艇場": f"{jcd_pad}:{venue_name}",
                    "一番近いレース": "本日の開催終了",
                    "締切時刻": "-"
                })

        st.dataframe(pd.DataFrame(venue_rows), width="stretch", hide_index=True)

# --- タブ3：本日のAI回収率・成績照合 ---
with tab3:
    today_hd_str = now_jst().strftime("%Y%m%d")
    render_mascot(f"本日（{today_hd_str}）に確定記録された公式買い目と、最新レース結果・払戻金を自動照合して当日の的中率・回収率を表示するよ！")

    last_t3_sync = st.session_state.get("last_t3_sync", 0.0)
    manual_sync = st.button("今すぐ最新結果と照合・再集計する", type="primary")

    if manual_sync or (time.time() - last_t3_sync > 60.0) or ("t3_data" not in st.session_state):
        with st.spinner("本日の確定レース結果と照合中..."):
            updated = settle_results()
            if manual_sync and updated > 0:
                st.success(f"新たに {updated} レース分の結果を確定・照合しました！")
            venue_df, day_logs = get_daily_venue_stats(today_hd_str)
            st.session_state["t3_data"] = (venue_df, day_logs)
            st.session_state["last_t3_sync"] = time.time()

    venue_df, day_logs = st.session_state.get("t3_data", (pd.DataFrame(), pd.DataFrame()))

    if day_logs.empty:
        st.info("本日の公式買い目ログはまだありません。「2. 〆切5分前 自動監視」で記録が蓄積されるとここに当日の集計が表示されます。")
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

# --- タブ4：指定した1場のレース結果＆AI的中判定 ---
with tab4:
    render_mascot("競艇場を1つ選んで、その日のレース結果とAI予想の的中判定を確認できるよ！")

    col4_1, col4_2 = st.columns(2)
    with col4_1:
        target_hd_tab4 = st.text_input("対象日 (YYYYMMDD)", value=now_jst().strftime("%Y%m%d"), key="tab4_hd")
    with col4_2:
        jcd_options_t4 = cached_active_venues(target_hd_tab4)
        selected_jcd_t4 = st.selectbox("競艇場を選択", jcd_options_t4, index=0, key="tab4_venue_select")
        jcd_t4 = selected_jcd_t4.split(":")[0]

    if st.button("選択した場の結果＆的中状況を取得する", type="primary", key="tab4_fetch_btn"):
        with st.spinner(f"{selected_jcd_t4} のレース結果とAI予想を照合中..."):
            venue_rows_t4 = []
            for rno_t4 in range(1, 13):
                res = get_race_result(str(target_hd_tab4), jcd_t4, rno_t4)
                win_combo = res.get("combo", "未確定") if res.get("finished") else "未確定"
                payout_val = res.get("payout", 0) if res.get("finished") else None
                payout_str = f"{int(payout_val):,}円" if payout_val is not None else "-"

                pred_df = get_existing_prediction(str(target_hd_tab4), jcd_t4, rno_t4)
                if pred_df is not None and not pred_df.empty:
                    picks = [str(x).strip() for x in pred_df["買い目"].tolist() if str(x).strip()]
                    ai_picks_str = f"{len(picks)}点"
                    if win_combo == "未確定":
                        ai_status = "結果待ち"
                    elif win_combo in picks:
                        ai_status = f"🎯 的中（{payout_str}）"
                    else:
                        ai_status = "❌ 不的中"
                else:
                    ai_picks_str = "－"
                    ai_status = "予想なし"

                venue_rows_t4.append({
                    "R": f"{rno_t4}R",
                    "確定3連単": win_combo,
                    "3連単払戻": payout_str,
                    "AI予想点数": ai_picks_str,
                    "AI的中判定": ai_status
                })

            st.session_state["tab4_single_result"] = (selected_jcd_t4, pd.DataFrame(venue_rows_t4))

    if "tab4_single_result" in st.session_state:
        v_label, res_df_t4 = st.session_state["tab4_single_result"]

        def style_hit_cell(val):
            if "🎯" in str(val):
                return "background-color: #dcfce7; color: #166534; font-weight: 800;"
            elif "❌" in str(val):
                return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
            return ""

        st.subheader(f"🚤 {v_label} レース結果・的中一覧")
        st.dataframe(res_df_t4.style.map(style_hit_cell, subset=["AI的中判定"]), width="stretch", hide_index=True)

# --- タブ5：場別・過去1ヶ月成績（今回は変更せず現状のまま維持） ---
with tab5:
    render_mascot("過去1ヶ月間（30日間）の競艇場別トータル的中率・回収率と、各場の毎日（日別）の的中率推移を自動更新でチェックできるよ！")

    last_t5_sync = st.session_state.get("last_t5_sync", 0.0)
    refresh_t5 = st.button("今すぐ過去1ヶ月成績を再取得する", type="primary")

    if refresh_t5 or (time.time() - last_t5_sync > 60.0) or ("t5_data" not in st.session_state):
        with st.spinner("過去30日間の確定ログを集計中..."):
            m_venue_df, m_daily_df = get_monthly_venue_stats(days=30)
            st.session_state["t5_data"] = (m_venue_df, m_daily_df)
            st.session_state["last_t5_sync"] = time.time()

    m_venue_df, m_daily_df = st.session_state.get("t5_data", (pd.DataFrame(), pd.DataFrame()))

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