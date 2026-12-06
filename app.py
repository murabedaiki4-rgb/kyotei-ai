import os
import pickle
import time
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
    get_venue_stats,
    fetch_all_venues_daily_results
)

JST = ZoneInfo("Asia/Tokyo")

def now_jst() -> datetime:
    return datetime.now(JST)

st.set_page_config(page_title="競艇3連単期待値AI（公式フォーメーション予想）", layout="wide")

# ==========================================
# 公式AI予想パラメータ（全ユーザー共通・完全固定）
# ==========================================
OFFICIAL_CONFIG = {
    "main_pts_min": 4,
    "main_pts_max": 8,
    "main_max_odds": 60.0,
    "ana_pts_min": 4,
    "ana_pts_max": 8,
    "ana_min_odds": 18.0,
    "ana_max_odds": 180.0,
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
    """フォーメーションから展開された買い目リスト（combos）を1点も欠かさずDataFrame化"""
    ev_map = {str(r["買い目"]): r for _, r in ev_df.iterrows()}
    rows = []
    for combo in combos:
        combo_str = str(combo)
        if combo_str in ev_map:
            r = ev_map[combo_str]
            rows.append({
                "買い目": combo_str,
                "区分": category,
                "AI的中確率(%)": float(r["AI的中確率(%)"]),
                "直前オッズ": float(r["直前オッズ"]),
                "期待値(EV)": float(r["期待値(EV)"]),
                "1着AI確率(%)": float(r["1着AI確率(%)"]),
            })
        else:
            c1 = int(combo_str.split("-")[0])
            sub_1st = ev_df[ev_df["買い目"].str.startswith(f"{c1}-")] if not ev_df.empty else pd.DataFrame()
            p1_val = float(sub_1st["1着AI確率(%)"].max()) if not sub_1st.empty else 0.0
            rows.append({
                "買い目": combo_str,
                "区分": category,
                "AI的中確率(%)": 0.0,
                "直前オッズ": 0.0,
                "期待値(EV)": 0.0,
                "1着AI確率(%)": p1_val,
            })
    return pd.DataFrame(rows)

def build_best_formation(
    ev_df: pd.DataFrame,
    min_pts: int,
    max_pts: int,
    exclude_combos: set = None,
    mode: str = "main",
    min_odds: float = 1.0,
    max_odds: float = 60.0,
    main_sum_prob: float = 0.0,
    ana_min_ev: float = 1.15
) -> dict:
    """先に1着・2着・3着のフォーメーション候補を決め、展開した買い目（combos）をそのまま返す"""
    if exclude_combos is None:
        exclude_combos = set()

    valid_df = ev_df[ev_df["直前オッズ"] > 0].copy()
    if valid_df.empty:
        return None

    lookup = {
        str(r["買い目"]): {
            "prob": float(r["AI的中確率(%)"]) / 100.0,
            "odds": float(r["直前オッズ"]),
            "ev": float(r["期待値(EV)"]),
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
                                    "sum_prob": round(sum_prob * 100, 2),
                                    "avg_ev": round(avg_ev, 2),
                                    "min_odds": min(odds_list),
                                    "max_odds": max(odds_list),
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
            "sum_prob": round(sum(probs) * 100, 2) if probs else 0.0,
            "avg_ev": round(sum(evs) / len(evs), 2) if evs else 0.0,
            "min_odds": min(odds_list) if odds_list else 0.0,
            "max_odds": max(odds_list) if odds_list else 0.0,
        }

    if mode == "ana" and best_candidate is not None:
        if best_candidate["avg_ev"] < ana_min_ev or (main_sum_prob >= 48.0 and best_candidate["avg_ev"] < 1.35):
            return None

    return best_candidate

def generate_official_formations(ev_df: pd.DataFrame) -> tuple[dict, dict]:
    """完全固定された公式ルールで本線・穴目フォーメーションを算出（重複ゼロ・オッズ帯厳密分離）"""
    cfg = OFFICIAL_CONFIG
    main_form = build_best_formation(
        ev_df,
        min_pts=cfg["main_pts_min"],
        max_pts=cfg["main_pts_max"],
        mode="main",
        min_odds=1.0,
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
        main_sum_prob=main_form["sum_prob"] if main_form else 0.0,
        ana_min_ev=cfg["ana_min_ev"]
    )
    return main_form, ana_form

def render_formation_panel(title: str, form_data: dict, ev_df: pd.DataFrame, is_main: bool = True) -> pd.DataFrame:
    box_cls = "form-main" if is_main else "form-ana"
    tag_color = "#1d4ed8" if is_main else "#b45309"
    category = "本線" if is_main else "穴目"

    combos = list(form_data["combos"])
    sub_df = _build_combos_df(combos, ev_df, category)

    b1_html = "".join([boat_badge_html(b) for b in form_data["g1"]])
    b2_html = "".join([boat_badge_html(b) for b in form_data["g2"]])
    b3_html = "".join([boat_badge_html(b) for b in form_data["g3"]])

    notation = f"{''.join(map(str, form_data['g1']))} - {''.join(map(str, form_data['g2']))} - {''.join(map(str, form_data['g3']))}"

    panel_html = (
        f'<div class="form-box {box_cls}">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">'
        f'<div style="font-size:18px; font-weight:900; color:{tag_color};">{title} 【{notation}】（計 {len(combos)}点）</div>'
        f'<div style="font-size:13px; font-weight:700; color:#334155;">'
        f'合成的中率: <b>{form_data["sum_prob"]:.2f}%</b> ／ 平均EV: <b>{form_data["avg_ev"]:.2f}</b> ／ オッズ帯: <b>{form_data["min_odds"]:.1f}〜{form_data["max_odds"]:.1f}倍</b>'
        f'</div></div>'
        f'<div class="form-row"><div class="form-label">1着</div><div>{b1_html}</div></div>'
        f'<div class="form-row"><div class="form-label">2着</div><div>{b2_html}</div></div>'
        f'<div class="form-row"><div class="form-label">3着</div><div>{b3_html}</div></div>'
        f'</div>'
    )
    st.markdown(panel_html, unsafe_allow_html=True)

    disp_df = sub_df.sort_values("期待値(EV)", ascending=False)
    pills = []
    for _, r in disp_df.iterrows():
        c1, c2, c3 = map(int, str(r["買い目"]).split("-"))
        badges = f"{boat_badge_html(c1, True)}{boat_badge_html(c2, True)}{boat_badge_html(c3, True)}"
        pills.append(
            f'<span class="combo-pill">{badges}'
            f'<span style="margin-left:6px; font-weight:700; color:#0f172a;">{float(r["直前オッズ"]):.1f}倍</span>'
            f'<span style="margin-left:5px; font-size:12px; color:#0284c7;">(EV {float(r["期待値(EV)"]):.2f})</span>'
            f'</span>'
        )
    st.markdown(f'<div style="margin-bottom:18px;">{"".join(pills)}</div>', unsafe_allow_html=True)
    return sub_df

def render_locked_saved_picks(saved_df: pd.DataFrame):
    combos = [str(c) for c in saved_df["買い目"].tolist()]
    g1 = sorted(list({int(c.split("-")[0]) for c in combos}))
    g2 = sorted(list({int(c.split("-")[1]) for c in combos}))
    g3 = sorted(list({int(c.split("-")[2]) for c in combos}))
    b1_html = "".join([boat_badge_html(b) for b in g1])
    b2_html = "".join([boat_badge_html(b) for b in g2])
    b3_html = "".join([boat_badge_html(b) for b in g3])
    rec_time = saved_df.iloc[0]["記録日時"]

    panel_html = (
        f'<div class="form-box form-main">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">'
        f'<div style="font-size:18px; font-weight:900; color:#1d4ed8;">🔒 公式確定記録済み買い目（計 {len(combos)}点・完全ロック）</div>'
        f'<div style="font-size:13px; font-weight:700; color:#334155;">公式確定日時: <b>{rec_time}</b></div>'
        f'</div>'
        f'<div class="form-row"><div class="form-label">1着</div><div>{b1_html}</div></div>'
        f'<div class="form-row"><div class="form-label">2着</div><div>{b2_html}</div></div>'
        f'<div class="form-row"><div class="form-label">3着</div><div>{b3_html}</div></div>'
        f'</div>'
    )
    st.markdown(panel_html, unsafe_allow_html=True)

    pills = []
    for _, r in saved_df.iterrows():
        c1, c2, c3 = map(int, str(r["買い目"]).split("-"))
        badges = f"{boat_badge_html(c1, True)}{boat_badge_html(c2, True)}{boat_badge_html(c3, True)}"
        pills.append(
            f'<span class="combo-pill">{badges}'
            f'<span style="margin-left:6px; font-weight:700; color:#0f172a;">{float(r["直前オッズ"]):.1f}倍</span>'
            f'<span style="margin-left:5px; font-size:12px; color:#0284c7;">(EV {float(r["期待値(EV)"]):.2f})</span>'
            f'</span>'
        )
    st.markdown(f'<div style="margin-bottom:18px;">{"".join(pills)}</div>', unsafe_allow_html=True)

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

    target_cols = [col for col in ["枠番", "展示進入"] if col in df.columns]
    return df.style.map(color_boat_cell, subset=target_cols)

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PKL):
        return None
    with open(MODEL_PKL, "rb") as f:
        return pickle.load(f)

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
                odd = odds_map.get(combo_str, 0.0)
                ev = combo_prob * odd if odd > 0 else 0.0

                rows.append({
                    "買い目": combo_str,
                    "AI的中確率(%)": round(combo_prob * 100, 2),
                    "直前オッズ": odd,
                    "期待値(EV)": round(ev, 2),
                    "1着AI確率(%)": round(prob_1[first] * 100, 1)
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
- **本線フォーメーション:** {OFFICIAL_CONFIG['main_pts_min']}〜{OFFICIAL_CONFIG['main_pts_max']}点（〜{OFFICIAL_CONFIG['main_max_odds']:.0f}倍）
- **穴目フォーメーション:** {OFFICIAL_CONFIG['ana_pts_min']}〜{OFFICIAL_CONFIG['ana_pts_max']}点（{OFFICIAL_CONFIG['ana_min_odds']:.0f}〜{OFFICIAL_CONFIG['ana_max_odds']:.0f}倍）
- **穴目採用基準:** 平均EV {OFFICIAL_CONFIG['ana_min_ev']:.2f}以上
- **1点あたり投資額:** {OFFICIAL_CONFIG['bet_unit']}円
- **記録タイミング:** 締切2〜7分前に自動ロック
    """)
    st.caption("※誰がいつ閲覧しても買い目と回収率がブレないよう、公式基準ルールは完全固定されています。")

    st.markdown("---")
    st.caption("【艇番カラー凡例】")
    legend_html = "".join([boat_badge_html(i) for i in range(1, 7)])
    st.markdown(legend_html, unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. レース買い目確認（公式ロック）",
    "2. 〆切5分前 自動監視",
    "3. 競艇場別 AI回収率・成績",
    "4. 本日の全場結果＆的中判定"
])

# --- タブ1：公式買い目確認（閲覧専用・ログ改ざん防止） ---
with tab1:
    render_mascot("公式AI基準ルールで統一しているから、誰が見ても同じ買い目＆同じ回収率になるよ！締切直前に記録されたレースは確定ロック表示になるからね！")

    col1, col2, col3 = st.columns(3)
    with col1:
        hd = st.text_input("開催日 (YYYYMMDD)", value=now_jst().strftime("%Y%m%d"))
    with col2:
        jcd_options = [f"{k}:{v}" for k, v in JCD_MAP.items()]
        selected_jcd = st.selectbox("競艇場を選択", jcd_options, index=11)
        jcd = selected_jcd.split(":")[0]
    with col3:
        rno = st.slider("レース番号 (R)", 1, 12, 12)

    if st.button("公式フォーメーション予想を表示する", type="primary"):
        existing_df = get_existing_prediction(hd, jcd, rno)

        if not existing_df.empty:
            render_mascot("このレースは締切直前の公式買い目が確定記録済みだよ！誰が見ても変わらない完全ロック買い目を表示するね。")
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

                        st.subheader(f"{selected_jcd} {rno}R（締切: {race['deadline']} / 風速: {before['wind_speed']}m / 波高: {before['wave_height']}cm）")
                        st.dataframe(style_racelist_df(merged), width="stretch", hide_index=True)

                        if not odds:
                            st.info("3連単オッズが未発売、または確定後のためフォーメーションを算出できません。")
                        else:
                            st.info("※このレースはまだ公式成績ログに確定記録される前のリアルタイム試算（プレビュー）です。締切2〜7分前に自動監視で公式確定されます。")
                            ev_df = predict_trifecta_ev(model_bundle, race["boats"], before, odds, jcd)
                            main_form, ana_form = generate_official_formations(ev_df)

                            if main_form:
                                if ana_form:
                                    total_pts = main_form["count"] + ana_form["count"]
                                    render_mascot(
                                        f"リアルタイム試算！本線 <b>{main_form['count']}点</b> ＋ 穴目 <b>{ana_form['count']}点</b>（合計 {total_pts}点）の二段構えだよ！"
                                    )
                                    col_m, col_a = st.columns(2)
                                    with col_m:
                                        render_formation_panel("本線フォーメーション（プレビュー）", main_form, ev_df, is_main=True)
                                    with col_a:
                                        render_formation_panel("穴目フォーメーション（プレビュー）", ana_form, ev_df, is_main=False)
                                else:
                                    render_mascot(
                                        f"ガチガチの鉄板レース判定！穴目の期待値が薄いから無理せず<b>【本線 {main_form['count']}点のみ】</b>で勝負するよ！"
                                    )
                                    col_m, col_a = st.columns(2)
                                    with col_m:
                                        render_formation_panel("本線フォーメーション（プレビュー）", main_form, ev_df, is_main=True)
                                    with col_a:
                                        st.markdown(
                                            '<div class="form-box form-skip">'
                                            '<div style="font-size:18px; font-weight:900; margin-bottom:8px;">穴目（ねらい目）フォーメーション 【見送り】</div>'
                                            '<div style="font-size:14px;">本線決着の確率が高く、穴目ゾーンに期待値基準を満たす買い目がないため、無駄打ち防止のため穴目は出しません。</div>'
                                            '</div>',
                                            unsafe_allow_html=True
                                        )

                            with st.expander("全120通りのAI確率・期待値一覧を見る"):
                                st.dataframe(ev_df, width="stretch", hide_index=True)
                except Exception as e:
                    st.error(f"エラー: {e}")

# --- タブ2：〆切5分前自動監視（公式ルール固定・初回のみ確定ロック記録） ---
with tab2:
    render_mascot("本日の全開催場をパトロール中！締切2〜7分前に入ったレースを公式固定ルールで1回だけ確定記録するよ！")
    today_hd = now_jst().strftime("%Y%m%d")

    if st.button("本日の全場スケジュールを読み込む"):
        with st.spinner("公式番組表アーカイブから全場スケジュールを一括取得中..."):
            schedule = get_daily_schedule_fast(today_hd)
            st.session_state["schedule"] = pd.DataFrame(schedule)
            st.success(f"全{len(schedule)}レースの締切時刻を0.5秒で取得しました！")

    if "schedule" in st.session_state and not st.session_state["schedule"].empty:
        sched_df = st.session_state["schedule"]
        auto_run = st.checkbox("自動監視をオンにする（30秒ごとに自動チェック＆公式確定記録）", value=False)

        now = now_jst()
        target_races = []
        for _, row in sched_df.iterrows():
            try:
                hh, mm = map(int, row["締切時刻"].split(":"))
                dl_dt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
                diff_min = (dl_dt - now).total_seconds() / 60.0
                if 2.0 <= diff_min <= 7.0:
                    target_races.append((row, round(diff_min, 1)))
            except Exception:
                pass

        if target_races:
            st.subheader(f"現在 〆切直前（2〜7分前）のレース: {len(target_races)}件")
            for row, rem_min in target_races:
                st.markdown(f"### {row['場名']} {row['R']}R（締切 {row['締切時刻']} / 残り約 {rem_min} 分）")
                existing_df = get_existing_prediction(row["hd"], row["jcd"], int(row["R"]))
                if not existing_df.empty:
                    render_locked_saved_picks(existing_df)
                    continue

                try:
                    race = get_racelist(row["hd"], row["jcd"], int(row["R"]))
                    before = get_beforeinfo(row["hd"], row["jcd"], int(row["R"]))
                    odds = get_odds3t(row["hd"], row["jcd"], int(row["R"]))
                    if odds:
                        ev_df = predict_trifecta_ev(model_bundle, race["boats"], before, odds, row["jcd"])
                        main_form, ana_form = generate_official_formations(ev_df)
                        if main_form:
                            c1, c2 = st.columns(2)
                            with c1:
                                df_m = render_formation_panel("本線フォーメーション", main_form, ev_df, is_main=True)
                            with c2:
                                if ana_form:
                                    df_a = render_formation_panel("穴目フォーメーション", ana_form, ev_df, is_main=False)
                                    combined_df = pd.concat([df_m, df_a], ignore_index=True).drop_duplicates(subset=["買い目"], keep="first").reset_index(drop=True)
                                else:
                                    st.info("鉄板レース判定のため穴目は見送り（本線のみ）")
                                    combined_df = df_m.drop_duplicates(subset=["買い目"], keep="first").reset_index(drop=True)
                            save_predictions(
                                row["hd"],
                                row["jcd"],
                                int(row["R"]),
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

# --- タブ3：競艇場別 AI回収率・成績照合 ---
with tab3:
    render_mascot("公式確定記録された買い目と、実際のレース結果・払戻金を照合して、競艇場ごとの回収率を集計するよ！")

    if st.button("公式サイトの最新結果と照合して回収率を更新する", type="primary"):
        with st.spinner("未確定レースの結果・払戻金を公式サイトから取得中..."):
            updated = settle_results()
            st.success(f"新たに {updated} レース分の結果を確定・照合しました！")

    venue_df, all_logs = get_venue_stats()

    if all_logs.empty:
        st.info("まだ公式買い目ログがありません。「2. 〆切5分前 自動監視」で記録が蓄積されるとここに集計されます。")
    else:
        unsettled_cnt = len(all_logs[~all_logs["確定済"]][["hd", "jcd", "rno"]].drop_duplicates())
        st.caption(f"記録済み総買い目数: {len(all_logs)}点（結果待ちレース数: {unsettled_cnt}レース）")

        if not venue_df.empty:
            total_bet = int(venue_df["総投資額"].sum())
            total_pay = int(venue_df["総払戻額"].sum())
            total_roi = round(total_pay / total_bet * 100, 2) if total_bet > 0 else 0.00

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("全場トータル回収率", f"{total_roi:.2f} %", delta=f"{total_roi - 100.0:+.2f} %")
            m2.metric("トータル収支", f"{total_pay - total_bet:+,} 円")
            m3.metric("総投資額", f"{total_bet:,} 円")
            m4.metric("総払戻額", f"{total_pay:,} 円")

            st.subheader("競艇場別 AI成績ランキング（回収率順）")

            def style_roi(val):
                if val >= 100.0:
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
            st.info("結果確定済みのレースがまだありません。レース終了後に上の「公式サイトの最新結果と照合して回収率を更新する」ボタンを押してください。")

        with st.expander("全買い目ログ履歴（的中・不的中詳細）"):
            disp_logs = all_logs.sort_values("記録日時", ascending=False).style.format({
                "AI的中確率(%)": "{:.2f}",
                "直前オッズ": "{:.1f}",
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