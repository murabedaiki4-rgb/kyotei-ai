import re
import traceback
import time
import pickle
from itertools import combinations
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd

from scraper import JCD_MAP, fetch_soup, get_racelist, get_beforeinfo, get_odds3t
from train import build_features, FEATURE_COLS, get_daily_schedule_fast
from logger import (
    get_today_active_venues,
    get_existing_prediction,
    save_predictions,
    settle_results
)

JST = ZoneInfo("Asia/Tokyo")
MODEL_PATH = "kyotei_lgb_model.pkl"

OFFICIAL_CONFIG = {
    "main_pts_min": 4,
    "main_pts_max": 8,
    "ana_pts_min": 4,
    "ana_pts_max": 8,
    "ana_min_ev": 1.10,
    "bet_unit": 100
}

def r2(val, default: float = 0.0) -> float:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return round(float(default), 2)
    try:
        return round(float(val), 2)
    except Exception:
        return round(float(default), 2)

def expand_formation(f1: list[int], f2: list[int], f3: list[int]) -> list[str]:
    combos = []
    for a in f1:
        for b in f2:
            if b == a:
                continue
            for c in f3:
                if c == a or c == b:
                    continue
                combo = f"{int(a)}-{int(b)}-{int(c)}"
                if combo not in combos:
                    combos.append(combo)
    return combos

def build_best_formation(
    ev_df: pd.DataFrame,
    min_pts: int = 4,
    max_pts: int = 8,
    exclude_combos: set | None = None,
    exclude_1st_boats: set | None = None,
    mode: str = "main",
    main_sum_prob: float = 0.00,
    ana_min_ev: float = 1.10
) -> dict | None:
    if exclude_combos is None:
        exclude_combos = set()
    if exclude_1st_boats is None:
        exclude_1st_boats = set()

    if ev_df is None or ev_df.empty:
        return None

    base_df = ev_df.copy()
    lookup = {
        str(r["買い目"]): {
            "prob": r2(r["AI的中確率(%)"]) / 100.0,
            "odds": r2(r["直前オッズ"]),
            "ev": r2(r["期待値(EV)"]),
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

    best_res = None
    best_score = -1.0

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
                            pts = len(combos)
                            if not (min_pts <= pts <= max_pts):
                                continue
                            if any(c in exclude_combos or c not in lookup for c in combos):
                                continue

                            probs = [lookup[c]["prob"] for c in combos]
                            evs = [lookup[c]["ev"] for c in combos]
                            odds_list = [lookup[c]["odds"] for c in combos if lookup[c]["odds"] > 0]

                            sum_prob = sum(probs)
                            mean_ev = sum(evs) / pts
                            min_o = min(odds_list) if odds_list else 0.00
                            max_o = max(odds_list) if odds_list else 0.00

                            if mode == "main":
                                if main_sum_prob > 0 and (sum_prob * 100.0) < main_sum_prob * 0.45:
                                    continue
                                score = sum_prob * 100.0 + mean_ev * 2.5 - pts * 0.35
                            else:
                                if mean_ev < ana_min_ev:
                                    continue
                                score = mean_ev * 12.0 + sum_prob * 40.0 - pts * 0.25

                            if score > best_score:
                                best_score = score
                                best_res = {
                                    "f1": sorted([int(x) for x in g1]),
                                    "f2": sorted([int(x) for x in g2]),
                                    "f3": sorted([int(x) for x in g3]),
                                    "combos": combos,
                                    "pts": pts,
                                    "sum_prob": r2(sum_prob * 100),
                                    "mean_ev": r2(mean_ev),
                                    "min_odds": r2(min_o),
                                    "max_odds": r2(max_o)
                                }

    if best_res is None:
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
        best_res = {
            "f1": g1_fb,
            "f2": g2_fb,
            "f3": g3_fb,
            "combos": combos,
            "pts": len(combos),
            "sum_prob": r2(sum(probs) * 100),
            "mean_ev": r2(sum(evs) / len(evs)),
            "min_odds": r2(min(odds_list)) if odds_list else 0.00,
            "max_odds": r2(max(odds_list)) if odds_list else 0.00
        }

    if mode == "ana" and best_res is not None:
        if best_res["mean_ev"] < ana_min_ev or (main_sum_prob >= 55.0 and best_res["mean_ev"] < 1.30):
            return None

    return best_res

def generate_official_formations(ev_df: pd.DataFrame) -> tuple[dict | None, dict | None]:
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
        exclude_1st_boats=set(main_form["f1"]) if main_form and len(main_form["f1"]) == 1 else set(),
        mode="ana",
        main_sum_prob=main_form["sum_prob"] if main_form else 0.00,
        ana_min_ev=cfg["ana_min_ev"]
    )
    return main_form, ana_form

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

    boats = [int(float(b)) for b in feat_df["枠番"].tolist()]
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
                odd = r2(odds_map.get(combo_str, 0.0))
                ev = r2(combo_prob * odd) if odd > 0 else 0.00

                rows.append({
                    "買い目": combo_str,
                    "AI的中確率(%)": r2(combo_prob * 100),
                    "直前オッズ": odd,
                    "期待値(EV)": ev,
                    "1着AI確率(%)": r2(prob_1[first] * 100)
                })

    res_df = pd.DataFrame(rows)
    return res_df.sort_values("期待値(EV)", ascending=False).reset_index(drop=True)

def get_venue_deadlines(hd: str, jcd: str) -> dict[int, str]:
    """指定場の1R〜12Rの締切予定時刻(HH:MM)を取得（出走表＋スケジュールフォールバック）"""
    jcd_pad = str(jcd).zfill(2)
    url = f"https://www.boatrace.jp/owpc/pc/race/racelist?rno=1&jcd={jcd_pad}&hd={hd}"
    deadlines: dict[int, str] = {}
    try:
        soup = fetch_soup(url)
        for table in soup.find_all("table"):
            text = table.get_text(" ", strip=True)
            if "締切予定時刻" in text or ("1R" in text and "12R" in text):
                times = re.findall(r"\b([0-2]?\d:[0-5]\d)\b", text)
                if len(times) >= 12:
                    for idx in range(12):
                        deadlines[idx + 1] = times[idx].zfill(5)
                    break
    except Exception:
        pass

    try:
        sched = get_daily_schedule_fast(hd)
        for item in sched:
            if str(item.get("jcd", "")).zfill(2) == jcd_pad:
                r_num = int(item.get("R", 0))
                dl_val = str(item.get("締切時刻", "")).strip()
                if 1 <= r_num <= 12 and re.match(r"^[0-2]?\d:[0-5]\d$", dl_val):
                    deadlines[r_num] = dl_val.zfill(5)
    except Exception:
        pass

    return deadlines

def run_auto_bot(max_diff_min: float = 15.0, min_diff_min: float = 1.0, force_test: bool = False):
    now = datetime.now(JST)
    hd = now.strftime("%Y%m%d")
    print(f"[{now.strftime('%Y-%m-%d %H:%M:%S')} JST] 自動監視Bot起動 (hd={hd})")

    try:
        settled_cnt = settle_results()
        print(f"  -> 結果確定更新: {settled_cnt} レース")
    except Exception as e:
        print(f"  -> 結果確定エラー: {e}")

    with open(MODEL_PATH, "rb") as f:
        model_bundle = pickle.load(f)

    active_jcds = get_today_active_venues(hd)
    print(f"  -> 本日開催場 ({len(active_jcds)}場): {[JCD_MAP.get(j, j) for j in active_jcds]}")

    recorded_races = 0

    for jcd in active_jcds:
        jcd_pad = str(jcd).zfill(2)
        venue_name = JCD_MAP.get(jcd_pad, jcd_pad)
        deadlines = get_venue_deadlines(hd, jcd_pad)
        if not deadlines:
            continue

        for rno in range(1, 13):
            dl_str = deadlines.get(rno)
            if not dl_str:
                continue

            hh, mm = map(int, dl_str.split(":"))
            dl_dt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
            diff_min = (dl_dt - now).total_seconds() / 60.0

            if not force_test:
                # 締切15分前〜締切1分前までを対象にする
                if not (min_diff_min <= diff_min <= max_diff_min):
                    continue

            existing = get_existing_prediction(hd, jcd_pad, rno)
            if not existing.empty:
                continue

            print(f"  -> [対象] {venue_name} {rno}R (締切 {dl_str}, 残り {diff_min:.2f}分) 予想生成中...")
            try:
                race = get_racelist(hd, jcd_pad, rno)
                if not race or race["boats"].empty:
                    continue

                before = get_beforeinfo(hd, jcd_pad, rno)
                if not isinstance(before, dict):
                    before = {"ex_data": {}, "wind_speed": 2, "wave_height": 2}

                odds_map = get_odds3t(hd, jcd_pad, rno)
                if not odds_map:
                    print("     3連単オッズ未取得のためスキップ")
                    continue

                ev_df = predict_trifecta_ev(model_bundle, race["boats"], before, odds_map, jcd_pad)
                main_form, ana_form = generate_official_formations(ev_df)

                category_map: dict[str, str] = {}
                target_combos: list[str] = []
                if main_form:
                    for c in main_form["combos"]:
                        if c not in category_map:
                            category_map[c] = "本線"
                            target_combos.append(c)
                if ana_form:
                    for c in ana_form["combos"]:
                        if c not in category_map:
                            category_map[c] = "狙い目"
                            target_combos.append(c)

                if not target_combos:
                    print("     公式条件に合致する買い目なし")
                    continue

                picks_df = ev_df[ev_df["買い目"].isin(target_combos)].copy()
                picks_df["区分"] = picks_df["買い目"].map(category_map).fillna("本線")
                saved = save_predictions(
                    hd=hd,
                    jcd=jcd_pad,
                    rno=rno,
                    picks_df=picks_df,
                    bet_unit=OFFICIAL_CONFIG["bet_unit"],
                    force_overwrite=False
                )
                if saved:
                    recorded_races += 1
                    print(f"     ✅ 記録完了: {venue_name} {rno}R ({len(picks_df)}点)")

                time.sleep(0.8)

            except Exception as e:
                print(f"     ⚠️ {venue_name} {rno}R 処理エラー: {e}")
                traceback.print_exc()

            if force_test and recorded_races >= 1:
                break
        if force_test and recorded_races >= 1:
            break

    print(f"完了: 新規記録 {recorded_races} レース")

if __name__ == "__main__":
    run_auto_bot()