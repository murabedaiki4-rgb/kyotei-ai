import os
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
    save_predictions,
    get_existing_prediction,
    settle_results,
    get_daily_venue_stats,
    get_monthly_venue_stats,
    fetch_all_venues_daily_results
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
    "main_max_odds": 60.00,
    "ana_pts_min": 4,
    "ana_pts_max": 8,
    "ana_min_odds": 18.00,
    "ana_max_odds": 180.00,
    "ana_min_ev": 1.15,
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
.combo-pill {
    display: inline-flex;
    align-items: center;
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 4px 10px;
    margin: 3px 4px;
    font-size: 13px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04);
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
        f'<div style="font-size:12px; color:#0284c7; margin-bottom:2px;">AIレーサーナビ「ボットちゃん」</div>'
        f'{message}'
        f'</div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)

def boat_badge_html(boat_no: int, small: bool = False) -> str:
    c = BOAT_COLORS.get(int(boat_no), {"bg": "#eee", "fg": "#000", "border": "#ccc"})
    cls = "boat-badge-sm" if small else "boat-badge"
    return f'<span class="{cls}" style="background:{c["bg"]}; color:{c["fg"]}; border:1.5px solid {c["border"]};">{boat_no}</span>'

def expand_formation(g1: list, g2: list, g3: list) -> list:
    combos = []
    for a in g1:
        for b in g2:
            if b == a:
                continue
            for c in g3:
                if c == a or c == b:
                    continue
                combo = f"{a}-{b}-{c}"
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
            c1 = int(combo_str.split("-")[0])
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
    mode: str = "main",
    min_odds: float = 1.00,
    max_odds: float = 60.00,
    main_sum_prob: float = 0.00,
    ana_min_ev: float = 1.15
) -> dict:
    if exclude_combos is None:
        exclude_combos = set()

    valid_df = ev_df[ev_df["直前オッズ"] > 0].copy()
    if valid_df.empty:
        return None

    lookup = {
        str(r["買い目"]): {
            "prob": _round2(r["AI的中確率(%)"]) / 100.0,
            "odds": _round2(r["直前オッズ"]),
            "ev": _round2(r["期待値(EV)"]),
        }
        for _, r in valid_df.iterrows()
    }

    boat_1st_score = (
        valid_df.groupby(valid_df["買い目"].str.split("-").str[0].astype(int))["1着AI確率(%)"]
        .max()
        .sort_values(ascending=False)
    )
    cand_1 = boat_1st_score.index.tolist()[:3]

    scored_df = valid_df[
        (~valid_df["買い目"].isin(exclude_combos)) &
        (valid_df["直前オッズ"] >= min_odds) &
        (valid_df["直前オッズ"] <= max_odds)
    ].copy()

    if scored_df.empty:
        return None

    if mode == "main":
        scored_df["score"] = (scored_df["AI的中確率(%)"] ** 0.65) * scored_df["期待値(EV)"]
    else:
        viable_ana = scored_df[scored_df["期待値(EV)"] >= 1.05]
        if main_sum_prob >= 45.0 and len(viable_ana) < min_pts:
            return None
        scored_df["score"] = (scored_df["AI的中確率(%)"] ** 0.35) * (scored_df["期待値(EV)"] ** 1.3)

    top_rows = scored_df.sort_values("score", ascending=False).head(24)
    if not cand_1:
        cand_1 = sorted(list({int(x.split("-")[0]) for x in top_rows["買い目"]}))[:3]
    cand_2 = sorted(list({int(x.split("-")[1]) for x in top_rows["買い目"]}))[:4]
    cand_3 = sorted(list({int(x.split("-")[2]) for x in top_rows["買い目"]}))[:5]

    best_candidate = None
    best_total_score = -1.0

    for r1 in range(1, min(3, len(cand_1) + 1)):
        for g1 in combinations(cand_1, r1):
            for r2 in range(1, min(4, len(cand_2) + 1)):
                for g2 in combinations(cand_2, r2):
                    for r3 in range(2, min(6, len(cand_3) + 1)):
                        for g3 in combinations(cand_3, r3):
                            combos = expand_formation(list(g1), list(g2), list(g3))
                            if not (min_pts <= len(combos) <= max_pts):
                                continue
                            if any(c in exclude_combos or c not in lookup for c in combos):
                                continue

                            odds_list = [lookup[c]["odds"] for c in combos]
                            if any(o < min_odds or o > max_odds for o in odds_list):
                                continue

                            probs = [lookup[c]["prob"] for c in combos]
                            evs = [lookup[c]["ev"] for c in combos]

                            sum_prob = sum(probs)
                            avg_ev = sum(evs) / len(evs)
                            if mode == "main":
                                obj = (sum_prob ** 0.7) * avg_ev
                            else:
                                obj = (sum_prob ** 0.4) * (avg_ev ** 1.4)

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
                                    "min_odds": _round2(min(odds_list)),
                                    "max_odds": _round2(max(odds_list)),
                                }

    if best_candidate is None:
        if mode == "ana":
            return None
        g1 = [int(cand_1[0])]
        g2 = [b for b in cand_2 if b != g1[0]][:2] or [b for b in range(1, 7) if b != g1[0]][:2]
        g3 = [b for b in cand_3 if b != g1[0]][:3] or [b for b in range(1, 7) if b != g1[0]][:3]
        combos = expand_formation(g1, g2, g3)
        if len(combos) > max_pts:
            combos = combos[:max_pts]
        if len(combos) < min_pts:
            extra = [
                str(c) for c in scored_df["買い目"].tolist()
                if str(c) not in combos and str(c) not in exclude_combos
            ]
            combos = (combos + extra)[:min_pts]

        probs = [lookup[c]["prob"] for c in combos if c in lookup]
        evs = [lookup[c]["ev"] for c in combos if c in lookup]
        odds_list = [lookup[c]["odds"] for c in combos if c in lookup]
        best_candidate = {
            "g1": sorted(list({int(c.split("-")[0]) for c in combos})),
            "g2": sorted(list({int(c.split("-")[1]) for c in combos})),
            "g3": sorted(list({int(c.split("-")[2]) for c in combos})),
            "combos": combos,
            "count": len(combos),
            "sum_prob": _round2(sum(probs) * 100) if probs else 0.00,
            "avg_ev": _round2(sum(evs) / len(evs)) if evs else 0.00,
            "min_odds": _round2(min(odds_list)) if odds_list else 0.00,
            "max_odds": _round2(max(odds_list)) if odds_list else 0.00,
        }

    if mode == "ana" and best_candidate is not None:
        if best_candidate["avg_ev"] < ana_min_ev or (main_sum_prob >= 48.0 and best_candidate["avg_ev"] < 1.35):
            return None

    return best_candidate

def generate_official_formations(ev_df: pd.DataFrame) -> tuple[dict, dict]:
    cfg = OFFICIAL_CONFIG
    main_form = build_best_formation(
        ev_df,
        min_pts=cfg["main_pts_min"],
        max_pts=cfg["main_pts_max"],
        mode="main",
        min_odds=1.00,
        max_odds=cfg["main_max_odds"]
    )
    ana_form = build_best_formation(
        ev_df,
        min_pts=cfg["ana_pts_min"],
        max_pts=cfg["ana_pts_max"],
        exclude_combos=set(main_form["combos"]) if main_form else set(),
        mode="ana",
        min_odds=cfg["ana_min_odds"],
        max_odds=cfg["ana_max_odds"],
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
        f'合成的中率: <b>{_round2(form_data["sum_prob"]):.2f}%</b> ／ 平均EV: <b>{_round2(form_data["avg_ev"]):.2f}</b> ／ オッズ帯: <b>{_round2(form_data["min_odds"]):.2f}〜{_round2(form_data["max_odds"]):.2f}倍</b>'
        f'</div></div>'
        f'<div class="form-row"><div class="form-label">1着</div><div>{b1_html}</div></div>'
        f'<div class="form-row"><div class="form-label">2着</div><div>{b2_html}</div></div>'
        f'<div class="form-row"><div class="form-label">3着</div><div>{b3_html}</div></div>'
        f'</div>'
    )
    st.markdown(panel_html, unsafe_allow_html=True)

    disp_df = sub_df.sort_values("期待値(EV)", ascending=False)
    pills = []
    for _, row_item in disp_df.iterrows():
        c1, c2, c3 = map(int, str(row_item["買い目"]).split("-"))
        badges = f"{boat_badge_html(c1, True)}{boat_badge_html(c2, True)}{boat_badge_html(c3, True)}"
        pills.append(
            f'<span class="combo-pill">{badges}'
            f'<span style="margin-left:6px; font-weight:700; color:#0f172a;">{_round2(row_item["直前オッズ"]):.2f}倍</span>'
            f'<span style="margin-left:5px; font-size:12px; color:#0284c7;">(EV {_round2(row_item["期待値(EV)"]):.2f})</span>'
            f'</span>'
        )
    st.markdown(f'<div style="margin-bottom:18px;">{"".join(pills)}</div>', unsafe_allow_html=True)
    return sub_df

def _render_single_locked_group(title: str, group_df: pd.DataFrame, rec_time: str, is_main: bool = True):
    box_cls = "form-main" if is_main else "form-ana"
    tag_color = "#1d4ed8" if is_main else "#b45309"

    combos = [str(c) for c in group_df["買い目"].tolist()]
    g1 = sorted(list({int(c.split("-")[0]) for c in combos}))
    g2 = sorted(list({int(c.split("-")[1]) for c in combos}))
    g3 = sorted(list({int(c.split("-")[2]) for c in combos}))
    b1_html = "".join([boat_badge_html(b) for b in g1])
    b2_html = "".join([boat_badge_html(b) for b in g2])
    b3_html = "".join([boat_badge_html(b) for b in g3])

    probs = [_round2(p) / 100.0 for p in group_df["AI的中確率(%)"].tolist()]
    evs = [_round2(e) for e in group_df["期待値(EV)"].tolist()]
    odds_list = [_round2(o) for o in group_df["直前オッズ"].tolist() if _round2(o) > 0]

    sum_prob = _round2(sum(probs) * 100)
    avg_ev = _round2(sum(evs) / len(evs)) if evs else 0.00
    min_o = _round2(min(odds_list)) if odds_list else 0.00
    max_o = _round2(max(odds_list)) if odds_list else 0.00
    notation = f"{''.join(map(str, g1))} - {''.join(map(str, g2))} - {''.join(map(str, g3))}"

    panel_html = (
        f'<div class="form-box {box_cls}">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">'
        f'<div style="font-size:18px; font-weight:900; color:{tag_color};">🔒 {title} 【{notation}】（計 {len(combos)}点）</div>'
        f'<div style="font-size:12px; font-weight:700; color:#334155;">'
        f'合成的中率: <b>{sum_prob:.2f}%</b> ／ 平均EV: <b>{avg_ev:.2f}</b> ／ オッズ: <b>{min_o:.2f}〜{max_o:.2f}倍</b> ／ <span class="nowrap-meta">確定: <b>{rec_time}</b></span>'
        f'</div></div>'
        f'<div class="form-row"><div class="form-label">1着</div><div>{b1_html}</div></div>'
        f'<div class="form-row"><div class="form-label">2着</div><div>{b2_html}</div></div>'
        f'<div class="form-row"><div class="form-label">3着</div><div>{b3_html}</div></div>'
        f'</div>'
    )
    st.markdown(panel_html, unsafe_allow_html=True)

    disp_df = group_df.sort_values("期待値(EV)", ascending=False)
    pills = []
    for _, row_item in disp_df.iterrows():
        c1, c2, c3 = map(int, str(row_item["買い目"]).split("-"))
        badges = f"{boat_badge_html(c1, True)}{boat_badge_html(c2, True)}{boat_badge_html(c3, True)}"
        pills.append(
            f'<span class="combo-pill">{badges}'
            f'<span style="margin-left:6px; font-weight:700; color:#0f172a;">{_round2(row_item["直前オッズ"]):.2f}倍</span>'
            f'<span style="margin-left:5px; font-size:12px; color:#0284c7;">(EV {_round2(row_item["期待値(EV)"]):.2f})</span>'
            f'</span>'
        )
    st.markdown(f'<div style="margin-bottom:18px;">{"".join(pills)}</div>', unsafe_allow_html=True)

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

@st.cache_data(ttl=45, show_spinner=False)
def cached_all_venues_results(hd_str: str) -> pd.DataFrame:
    return fetch_all_venues_daily_results(hd_str)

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

    boats = feat_df["枠番"].tolist()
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
    st.markdown("<div style='text-align:center; font-weight:bold; color:#0284c7; margin-bottom:12px;'>AIレーサーナビ：ボットちゃん</div>", unsafe_allow_html=True)
    st.header("公式AI基準ルール（固定）")
    st.markdown(f"""
- **本線フォーメーション:** {OFFICIAL_CONFIG['main_pts_min']}〜{OFFICIAL_CONFIG['main_pts_max']}点（〜{OFFICIAL_CONFIG['main_max_odds']:.2f}倍）
- **狙い目フォーメーション:** {OFFICIAL_CONFIG['ana_pts_min']}〜{OFFICIAL_CONFIG['ana_pts_max']}点（{OFFICIAL_CONFIG['ana_min_odds']:.2f}〜{OFFICIAL_CONFIG['ana_max_odds']:.2f}倍）
- **狙い目採用基準:** 平均EV {OFFICIAL_CONFIG['ana_min_ev']:.2f}以上
- **1点あたり投資額:** {OFFICIAL_CONFIG['bet_unit']}円
- **記録タイミング:** 締切2〜7分前に自動ロック
    """)
    st.caption("※誰がいつ閲覧しても買い目と回収率がブレないよう、公式基準ルールは完全固定されています。")

    st.markdown("---")
    st.caption("【艇番カラー凡例】")
    legend_html = "".join([boat_badge_html(i) for i in range(1, 7)])
    st.markdown(legend_html, unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. レース買い目確認（公式ロック）",
    "2. 〆切5分前 自動監視",
    "3. 本日のAI回収率・成績",
    "4. 本日の全場結果＆的中判定",
    "5. 場別・過去1ヶ月成績"
])

# --- タブ1：公式買い目確認（閲覧専用・ログ改ざん防止） ---
with tab1:
    render_mascot("公式AI基準ルールで統一しているから、誰が見ても同じ買い目＆同じ回収率になるよ！締切直前に記録されたレースは確定ロック表示になるからね！")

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
            render_mascot("このレースは締切直前の公式買い目が確定記録済みだよ！本線と狙い目を分けて表示するね。")
            render_locked_saved_picks(existing_df)
        else:
            with st.spinner("直前情報・オッズ取得＆公式フォーメーション算出中..."):
                try:
                    race = get_racelist(hd, jcd, rno)
                    before = get_beforeinfo(hd, jcd, rno)
                    odds = get_odds3t(hd, jcd, rno)

                    if race["boats"].empty:
                        st.warning("レースデータが見つかりませんでした。")
                    else:
                        ex_df = pd.DataFrame.from_dict(before["ex_data"], orient="index").reset_index().rename(columns={"index": "枠番"})
                        merged = pd.merge(race["boats"], ex_df, on="枠番", how="left")

                        disp_merged = merged.copy()
                        for col, fmt in [("展示タイム", "{:.2f}"), ("展示ST", "{:.2f}")]:
                            if col in disp_merged.columns:
                                def _fmt_ex(v, _fmt=fmt):
                                    if v is None or pd.isna(v):
                                        return "未発表"
                                    try:
                                        return _fmt.format(float(v))
                                    except Exception:
                                        return "未発表"
                                disp_merged[col] = disp_merged[col].apply(_fmt_ex)

                        st.subheader(f"{selected_jcd} {rno}R（締切: {race['deadline']} / 風速: {_round2(before['wind_speed']):.2f}m / 波高: {_round2(before['wave_height']):.2f}cm）")
                        st.dataframe(style_racelist_df(disp_merged), width="stretch", hide_index=True)

                        if not odds:
                            st.info("3連単オッズが未発売、または締切後のため取得できませんでした（オッズ0件）。")
                        else:
                            st.info("※このレースはまだ公式成績ログに確定記録される前のリアルタイム試算（プレビュー）です。締切2〜7分前に自動監視で公式確定されます。")
                            ev_df = predict_trifecta_ev(model_bundle, race["boats"], before, odds, jcd)
                            main_form, ana_form = generate_official_formations(ev_df)

                            if main_form:
                                if ana_form:
                                    total_pts = main_form["count"] + ana_form["count"]
                                    render_mascot(
                                        f"リアルタイム試算！本線 <b>{main_form['count']}点</b> ＋ 狙い目 <b>{ana_form['count']}点</b>（合計 {total_pts}点）の二段構えだよ！"
                                    )
                                    col_m, col_a = st.columns(2)
                                    with col_m:
                                        render_formation_panel("本線フォーメーション（プレビュー）", main_form, ev_df, is_main=True)
                                    with col_a:
                                        render_formation_panel("狙い目フォーメーション（プレビュー）", ana_form, ev_df, is_main=False)
                                else:
                                    render_mascot(
                                        f"ガチガチの鉄板レース判定！狙い目の期待値が薄いから無理せず<b>【本線 {main_form['count']}点のみ】</b>で勝負するよ！"
                                    )
                                    col_m, col_a = st.columns(2)
                                    with col_m:
                                        render_formation_panel("本線フォーメーション（プレビュー）", main_form, ev_df, is_main=True)
                                    with col_a:
                                        st.markdown(
                                            '<div class="form-box form-skip">'
                                            '<div style="font-size:18px; font-weight:900; margin-bottom:8px;">狙い目フォーメーション 【見送り】</div>'
                                            '<div style="font-size:14px;">本線決着の確率が高く、狙い目ゾーンに期待値基準を満たす買い目がないため、無駄打ち防止のため狙い目は出しません。</div>'
                                            '</div>',
                                            unsafe_allow_html=True
                                        )
                            else:
                                positive_odds = [v for v in odds.values() if v > 0]
                                st.warning(
                                    f"オッズ取得件数: {len(odds)}件（有効: {len(positive_odds)}件 / 最小: {min(positive_odds) if positive_odds else 0:.2f}倍 / 最大: {max(positive_odds) if positive_odds else 0:.2f}倍）のため条件内のフォーメーションを生成できませんでした。"
                                )

                            with st.expander("全120通りのAI確率・期待値一覧を見る"):
                                st.dataframe(
                                    ev_df.style.format({
                                        "AI的中確率(%)": "{:.2f}",
                                        "直前オッズ": "{:.2f}",
                                        "期待値(EV)": "{:.2f}",
                                        "1着AI確率(%)": "{:.2f}"
                                    }),
                                    width="stretch",
                                    hide_index=True
                                )
                except Exception as e:
                    st.error(f"エラー: {e}")
                    st.code(traceback.format_exc())

# --- タブ2：〆切5分前自動監視（公式ルール固定・初回のみ確定ロック記録） ---
with tab2:
    render_mascot("本日の全開催場をパトロール中！締切2〜7分前に入ったレースを公式固定ルールで1回だけ確定記録するよ！")
    today_hd = now_jst().strftime("%Y%m%d")

    if st.button("本日の全場スケジュールを読み込む"):
        with st.spinner("公式番組表アーカイブから全場スケジュールを一括取得中..."):
            schedule = get_daily_schedule_fast(today_hd)
            st.session_state["schedule"] = pd.DataFrame(schedule)
            st.success(f"全{len(schedule)}レースの締切時刻を取得しました！")

    if "schedule" in st.session_state and not st.session_state["schedule"].empty:
        sched_df = st.session_state["schedule"]
        auto_run = st.checkbox("自動監視をオンにする（30秒ごとに自動チェック＆公式確定記録）", value=False)

        now = now_jst()
        target_races = []
        for _, row_item in sched_df.iterrows():
            try:
                hh, mm = map(int, str(row_item["締切時刻"]).split(":"))
                dl_dt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
                diff_min = (dl_dt - now).total_seconds() / 60.0
                if 2.0 <= diff_min <= 7.0:
                    target_races.append((row_item, _round2(diff_min)))
            except Exception:
                pass

        if target_races:
            st.subheader(f"現在 〆切直前（2〜7分前）のレース: {len(target_races)}件")
            for row_item, rem_min in target_races:
                st.markdown(f"### {row_item['場名']} {row_item['R']}R（締切 {row_item['締切時刻']} / 残り約 {rem_min:.2f} 分）")
                existing_df = get_existing_prediction(row_item["hd"], row_item["jcd"], int(row_item["R"]))
                if not existing_df.empty:
                    render_locked_saved_picks(existing_df)
                    continue

                try:
                    race = get_racelist(row_item["hd"], row_item["jcd"], int(row_item["R"]))
                    before = get_beforeinfo(row_item["hd"], row_item["jcd"], int(row_item["R"]))
                    odds = get_odds3t(row_item["hd"], row_item["jcd"], int(row_item["R"]))
                    if odds:
                        ev_df = predict_trifecta_ev(model_bundle, race["boats"], before, odds, row_item["jcd"])
                        main_form, ana_form = generate_official_formations(ev_df)
                        if main_form:
                            c1, c2 = st.columns(2)
                            with c1:
                                df_m = render_formation_panel("本線フォーメーション", main_form, ev_df, is_main=True)
                            with c2:
                                if ana_form:
                                    df_a = render_formation_panel("狙い目フォーメーション", ana_form, ev_df, is_main=False)
                                    combined_df = pd.concat([df_m, df_a], ignore_index=True).drop_duplicates(subset=["買い目"], keep="first").reset_index(drop=True)
                                else:
                                    st.info("鉄板レース判定のため狙い目は見送り（本線のみ）")
                                    combined_df = df_m.drop_duplicates(subset=["買い目"], keep="first").reset_index(drop=True)
                            save_predictions(
                                row_item["hd"],
                                row_item["jcd"],
                                int(row_item["R"]),
                                combined_df,
                                bet_unit=OFFICIAL_CONFIG["bet_unit"],
                                force_overwrite=False
                            )
                except Exception as e:
                    st.error(f"取得エラー: {e}")
        else:
            st.info(f"現在時刻（{now.strftime('%H:%M:%S')} JST）時点で、締切2〜7分前のレースはありません。")

        if auto_run:
            time.sleep(30)
            st.rerun()

# --- タブ3：本日のAI回収率・成績照合（当日分専用・自動更新対応） ---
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

# --- タブ4：本日の全場結果＆AI的中判定 ---
with tab4:
    render_mascot("本日の全開催場の確定3連単・払戻金と、AIの公式予想が的中したかどうかを場ごとに一覧チェックできるよ！")

    target_hd_tab4 = st.text_input("対象日 (YYYYMMDD)", value=now_jst().strftime("%Y%m%d"), key="tab4_hd")
    if st.button("全開催場の最新結果＆的中状況を取得する", type="primary"):
        with st.spinner("全開催場・全レースの確定結果とAIログを照合中..."):
            daily_res_df = cached_all_venues_results(target_hd_tab4)
            st.session_state["daily_res_df"] = daily_res_df

    if "daily_res_df" in st.session_state and not st.session_state["daily_res_df"].empty:
        res_df = st.session_state["daily_res_df"]

        filter_mode = st.radio("表示フィルター", ["全レース表示", "AI予想済みレースのみ", "🎯 的中レースのみ"], horizontal=True)
        disp_df = res_df.copy()
        if filter_mode == "AI予想済みレースのみ":
            disp_df = disp_df[disp_df["AI予想点数"] != "－"]
        elif filter_mode == "🎯 的中レースのみ":
            disp_df = disp_df[disp_df["AI的中判定"].str.contains("🎯", na=False)]

        venues = disp_df["競艇場"].unique().tolist()
        if not venues:
            st.info("該当するレースがありません。")
        else:
            selected_venue_filter = st.selectbox("競艇場で絞り込み", ["すべての開催場"] + venues)
            if selected_venue_filter != "すべての開催場":
                venues = [selected_venue_filter]

            def style_hit_cell(val):
                if "🎯" in str(val):
                    return "background-color: #dcfce7; color: #166534; font-weight: 800;"
                elif "❌" in str(val):
                    return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
                return ""

            for v in venues:
                v_sub = disp_df[disp_df["競艇場"] == v].drop(columns=["場コード", "競艇場"])
                hit_cnt = v_sub["AI的中判定"].str.contains("🎯", na=False).sum()
                pred_cnt = (v_sub["AI予想点数"] != "－").sum()
                st.subheader(f"🚤 ボートレース{v}（AI予想: {pred_cnt}R ／ 🎯的中: {hit_cnt}R）")
                st.dataframe(v_sub.style.map(style_hit_cell, subset=["AI的中判定"]), width="stretch", hide_index=True)

# --- タブ5：場別・過去1ヶ月成績（日別詳細付き・自動更新対応） ---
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