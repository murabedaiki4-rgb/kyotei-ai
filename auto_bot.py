import re
import time
import pickle
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd

from scraper import JCD_MAP, fetch_soup, get_racelist, get_beforeinfo, get_odds3t
from train import build_features, FEATURE_COLS
from logger import (
    get_today_active_venues,
    get_existing_prediction,
    save_predictions,
    settle_results
)

JST = ZoneInfo("Asia/Tokyo")
MODEL_PATH = "kyotei_lgb_model.pkl"

# app.py と完全に同じ公式ルール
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

def expand_formation(f1: list[int], f2: list[int], f3: list[int]) -> list[str]:
    combos = []
    for a in f1:
        for b in f2:
            if b == a:
                continue
            for c in f3:
                if c == a or c == b:
                    continue
                combos.append(f"{a}-{b}-{c}")
    return combos

def build_best_formation(
    ev_df: pd.DataFrame,
    min_pts: int = 4,
    max_pts: int = 8,
    exclude_combos: set | None = None,
    mode: str = "main",
    min_odds: float = 1.0,
    max_odds: float = 999.0,
    main_sum_prob: float = 0.0,
    ana_min_ev: float = 1.0
) -> dict | None:
    if exclude_combos is None:
        exclude_combos = set()

    df = ev_df[
        (ev_df["直前オッズ"] >= min_odds) &
        (ev_df["直前オッズ"] <= max_odds) &
        (~ev_df["買い目"].isin(exclude_combos))
    ].copy()

    if df.empty:
        return None

    prob_map = dict(zip(df["買い目"], df["AI的中確率(%)"] / 100.0))
    ev_map = dict(zip(df["買い目"], df["期待値(EV)"]))
    odds_map = dict(zip(df["買い目"], df["直前オッズ"]))

    boats = [1, 2, 3, 4, 5, 6]
    best_res = None
    best_score = -1e9

    for a in boats:
        f1 = [a]
        for b_mask in range(1, 64):
            f2 = [b for b in boats if (b_mask >> (b - 1)) & 1 and b != a]
            if not f2 or len(f2) > 4:
                continue
            for c_mask in range(1, 64):
                f3 = [c for c in boats if (c_mask >> (c - 1)) & 1]
                if not f3 or len(f3) > 5:
                    continue

                combos = expand_formation(f1, f2, f3)
                pts = len(combos)
                if pts < min_pts or pts > max_pts:
                    continue
                if any(c not in prob_map for c in combos):
                    continue

                sum_prob = sum(prob_map[c] for c in combos)
                mean_ev = sum(ev_map[c] for c in combos) / pts
                min_o = min(odds_map[c] for c in combos)
                max_o = max(odds_map[c] for c in combos)

                if mode == "main":
                    if main_sum_prob > 0 and sum_prob < main_sum_prob * 0.45:
                        continue
                    score = sum_prob * 100.0 + mean_ev * 2.5 - pts * 0.35
                else:
                    if mean_ev < ana_min_ev:
                        continue
                    score = mean_ev * 12.0 + sum_prob * 40.0 - pts * 0.25

                if score > best_score:
                    best_score = score
                    best_res = {
                        "f1": f1,
                        "f2": f2,
                        "f3": f3,
                        "combos": combos,
                        "pts": pts,
                        "sum_prob": sum_prob,
                        "mean_ev": mean_ev,
                        "min_odds": min_o,
                        "max_odds": max_o
                    }
    return best_res

def generate_official_formations(ev_df: pd.DataFrame) -> tuple[dict | None, dict | None]:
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

def get_venue_deadlines(hd: str, jcd: str) -> dict[int, str]:
    """指定場の1R〜12Rの締切予定時刻(HH:MM)を出走表ページから一括取得"""
    url = f"https://www.boatrace.jp/owpc/pc/race/racelist?rno=1&jcd={jcd}&hd={hd}"
    deadlines = {}
    try:
        soup = fetch_soup(url)
        for table in soup.find_all("table"):
            text = table.get_text(" ", strip=True)
            if "締切予定時刻" in text or ("1R" in text and "12R" in text):
                times = re.findall(r"\b([0-2]?\d:[0-5]\d)\b", text)
                if len(times) >= 12:
                    for idx in range(12):
                        deadlines[idx + 1] = times[idx].zfill(5)
                    return deadlines
    except Exception:
        pass
    return deadlines

def run_auto_bot(window_min_before: int = 12, window_min_after: int = 1, force_test: bool = False):
    now = datetime.now(JST)
    hd = now.strftime("%Y%m%d")
    print(f"[{now.strftime('%Y-%m-%d %H:%M:%S')} JST] 自動監視Bot起動 (hd={hd})")

    # 1. まず未確定レースの着順・払戻金を自動確定
    try:
        settled_cnt = settle_results()
        print(f"  -> 結果確定更新: {settled_cnt} レース")
    except Exception as e:
        print(f"  -> 結果確定エラー: {e}")

    # 2. モデルのロード
    with open(MODEL_PATH, "rb") as f:
        model_bundle = pickle.load(f)

    # 3. 本日開催場の取得
    active_jcds = get_today_active_venues(hd)
    print(f"  -> 本日開催場 ({len(active_jcds)}場): {[JCD_MAP.get(j, j) for j in active_jcds]}")

    recorded_races = 0

    for jcd in active_jcds:
        venue_name = JCD_MAP.get(jcd, jcd)
        deadlines = get_venue_deadlines(hd, jcd)
        if not deadlines:
            continue

        for rno in range(1, 13):
            dl_str = deadlines.get(rno)
            if not dl_str:
                continue

            hh, mm = map(int, dl_str.split(":"))
            dl_dt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
            diff_min = (dl_dt - now).total_seconds() / 60.0

            # 締切12分前〜締切1分前（GitHub Actionsの実行遅延を考慮した幅）のレースを対象
            if not force_test:
                if not (window_min_after <= diff_min <= window_min_before):
                    continue

            # すでに記録済みならスキップ（ロック厳守）
            existing = get_existing_prediction(hd, jcd, rno)
            if not existing.empty:
                continue

            print(f"  -> [対象] {venue_name} {rno}R (締切 {dl_str}, 残り {diff_min:.1f}分) 予想生成中...")
            try:
                race = get_racelist(hd, jcd, rno)
                if not race or race["boats"].empty:
                    continue

                before = get_beforeinfo(hd, jcd, rno)
                ex_data = before.get("ex_data", {}) if isinstance(before, dict) else {}
                if not ex_data:
                    print(f"     展示情報未公開のためスキップ")
                    continue

                odds_map = get_odds3t(hd, jcd, rno)
                if not odds_map:
                    print(f"     3連単オッズ未取得のためスキップ")
                    continue

                ev_df = predict_trifecta_ev(model_bundle, race["boats"], before, odds_map, jcd)
                main_form, ana_form = generate_official_formations(ev_df)

                target_combos = []
                if main_form:
                    target_combos.extend(main_form["combos"])
                if ana_form:
                    for c in ana_form["combos"]:
                        if c not in target_combos:
                            target_combos.append(c)

                if not target_combos:
                    print(f"     公式条件に合致する買い目なし")
                    continue

                picks_df = ev_df[ev_df["買い目"].isin(target_combos)].copy()
                saved = save_predictions(
                    hd=hd,
                    jcd=jcd,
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

            # テストモード時は1レースだけ記録して動作確認
            if force_test and recorded_races >= 1:
                break
        if force_test and recorded_races >= 1:
            break

    print(f"完了: 新規記録 {recorded_races} レース")

if __name__ == "__main__":
    run_auto_bot()