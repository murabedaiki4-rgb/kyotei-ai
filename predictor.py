"""予想ロジック（app.py と auto_bot.py の共通部分）

旧版からの主な変更点
1. 3連単確率を「温度付きPlackett-Luce」で計算（学習時に実際の3連単結果で較正済み）
2. モデル確率とオッズ（市場の見立て）を対数で混ぜて確率を補正
   → モデル単独の確率は大穴ほど過大評価になりやすく、EV>1 の買い目の多くが
     「モデルの誤差」になってしまうため。
3. フォーメーションの選び方を「的中率 × 回収期待値」のバランスで総当たり探索。
   本線が圧倒的なレースは穴目を出さず、本線の点数も絞る。
"""
import math
from itertools import combinations
import numpy as np
import pandas as pd
from train import build_features, FEATURE_COLS, MODEL_VERSION, trifecta_probs_from_scores

# ==========================================
# 公式AI予想パラメータ（全ユーザー共通・固定）
#   ※ 初期値です。ログが数千レース溜まったら見直してください。
# ==========================================
BET_CONFIG = {
    "model_weight": 0.6,          # 確率の混ぜ方: モデル^w × 市場^(1-w)。1.0でモデルのみ、0.0でオッズのみ
    "main_pts": (4, 8),           # 通常時の本線フォーメーション点数
    "main_pts_strong": (2, 5),    # 本線が圧倒的なときは点数を絞る
    "ana_pts": (3, 6),            # 穴目フォーメーション点数
    "strong_win_prob": 0.55,      # 1着本命の確率がこれ以上 かつ…
    "strong_cover": 0.40,         # …本線の合成的中率がこれ以上なら「本線が圧倒的」→ 穴目なし
    "ana_min_ev": 0.0,            # 穴目の最低平均期待値。0なら本線が圧倒的でない限り必ず出す
                                  # （1.0などにすると「妙味がある時だけ」穴目を出す）
    "bet_unit": 100,
}

def check_model_bundle(bundle) -> None:
    if not isinstance(bundle, dict) or bundle.get("version") != MODEL_VERSION:
        raise RuntimeError("モデルの形式が古いです。`python train.py` で再学習してください。")


def market_probs(odds_map: dict) -> dict:
    """オッズから市場の推定確率を計算（控除率分を正規化で取り除く）"""
    inv = {c: 1.0 / o for c, o in odds_map.items() if o and o > 0}
    z = sum(inv.values())
    return {c: v / z for c, v in inv.items()} if z > 0 else {}


def blend_probs(p_model: dict, p_market: dict, w: float) -> dict:
    keys = [c for c in p_model if c in p_market]
    logp = {c: w * math.log(max(p_model[c], 1e-12)) + (1 - w) * math.log(max(p_market[c], 1e-12)) for c in keys}
    m = max(logp.values())
    ex = {c: math.exp(v - m) for c, v in logp.items()}
    z = sum(ex.values())
    return {c: v / z for c, v in ex.items()}


def predict_trifecta_ev(model_bundle, race_boats: pd.DataFrame, before_info: dict, odds_map: dict, jcd: str,
                        cfg: dict = BET_CONFIG) -> pd.DataFrame:
    check_model_bundle(model_bundle)
    feat_df = build_features(race_boats, before_info, jcd)
    scores = model_bundle["model"].predict(feat_df[FEATURE_COLS])
    boats = [int(b) for b in feat_df["枠番"].tolist()]
    p_model, p_win = trifecta_probs_from_scores(boats, scores, model_bundle["temps"])

    odds_map = {c: float(o) for c, o in (odds_map or {}).items() if o and float(o) > 0}
    q = market_probs({c: o for c, o in odds_map.items() if c in p_model})
    use_market = len(q) >= 20
    p_final = blend_probs(p_model, q, cfg["model_weight"]) if use_market else p_model

    rows = []
    for combo, pm in p_model.items():
        p = p_final.get(combo, 0.0)
        odd = odds_map.get(combo, 0.0)
        first = int(combo.split("-")[0])
        rows.append({
            "買い目": combo,
            "AI的中確率(%)": round(p * 100, 2),
            "モデル確率(%)": round(pm * 100, 2),
            "市場確率(%)": round(q.get(combo, 0.0) * 100, 2),
            "直前オッズ": round(odd, 2),
            "期待値(EV)": round(p * odd, 2) if odd > 0 else 0.0,
            "1着AI確率(%)": round(p_win[first] * 100, 2),
        })
    return pd.DataFrame(rows).sort_values("期待値(EV)", ascending=False).reset_index(drop=True)


def _all_subsets(items: list, min_size: int, max_size: int) -> list:
    out = []
    for r in range(min_size, min(max_size, len(items)) + 1):
        out += [list(c) for c in combinations(items, r)]
    return out


def _search_formation(lookup: dict, boats: list, g1_cands: list, pts_range: tuple,
                      exclude: set, objective) -> dict | None:
    """1着/2着/3着の艇の組み合わせを総当たりし、objective が最大のフォーメーションを返す"""
    best, best_score = None, -float("inf")
    g23 = _all_subsets(boats, 1, 5)
    for g1 in _all_subsets(g1_cands, 1, 2):
        for g2 in g23:
            for g3 in g23:
                combos = [f"{a}-{b}-{c}" for a in g1 for b in g2 for c in g3 if a != b and a != c and b != c]
                n = len(combos)
                if not (pts_range[0] <= n <= pts_range[1]):
                    continue
                if any(c in exclude or c not in lookup for c in combos):
                    continue
                probs = [lookup[c][0] for c in combos]
                evs = [lookup[c][0] * lookup[c][1] for c in combos]
                sum_prob, avg_ev = sum(probs), sum(evs) / n
                score = objective(sum_prob, avg_ev, n)
                if score is not None and score > best_score:
                    best_score = score
                    best = {
                        "g1": sorted(g1), "g2": sorted(g2), "g3": sorted(g3),
                        "combos": combos, "count": n,
                        "sum_prob": round(sum_prob * 100, 2), "avg_ev": round(avg_ev, 2),
                    }
    return best


def build_formations(ev_df: pd.DataFrame, cfg: dict = BET_CONFIG) -> tuple[dict | None, dict | None, bool]:
    """本線フォーメーション（必ず出す）と穴目フォーメーション（条件付き）を作る。
    戻り値: (本線, 穴目 or None, 本線が圧倒的か)"""
    if ev_df is None or ev_df.empty:
        return None, None, False

    lookup = {r["買い目"]: (r["AI的中確率(%)"] / 100.0, r["直前オッズ"]) for _, r in ev_df.iterrows()}
    has_odds = (ev_df["直前オッズ"] > 0).sum() >= 20
    if has_odds:
        lookup = {c: v for c, v in lookup.items() if v[1] > 0}

    first = ev_df["買い目"].str.split("-").str[0].astype(int)
    win_prob = (ev_df["AI的中確率(%)"] / 100.0).groupby(first).sum().sort_values(ascending=False)
    ranked = [int(b) for b in win_prob.index]
    boats = sorted({int(x) for c in lookup for x in c.split("-")})

    # --- 本線: 1着は上位2艇まで。的中率と回収期待値のバランスが最も良い形 ---
    def main_obj(sum_prob, avg_ev, n):
        if not has_odds:
            return sum_prob - 0.01 * n
        return avg_ev * (sum_prob ** 0.5)

    strong_candidate = win_prob.iloc[0] >= cfg["strong_win_prob"]
    main = None
    if strong_candidate:
        main = _search_formation(lookup, boats, ranked[:1], cfg["main_pts_strong"], set(), main_obj)
    is_strong = bool(main and main["sum_prob"] / 100.0 >= cfg["strong_cover"])
    if not is_strong:
        main = _search_formation(lookup, boats, ranked[:2], cfg["main_pts"], set(), main_obj)
    if main is None:  # 念のため点数条件を緩めて必ず出す
        main = _search_formation(lookup, boats, ranked[:2], (1, 12), set(), main_obj)

    # --- 穴目: 本線と別の1着（別展開）。本線が圧倒的なら出さない ---
    ana = None
    if main and has_odds and not is_strong:
        alt_first = [b for b in ranked if b not in main["g1"]][:3]

        def ana_obj(sum_prob, avg_ev, n):
            if avg_ev < cfg["ana_min_ev"]:
                return None
            return avg_ev * (sum_prob ** 0.3)

        ana = _search_formation(lookup, boats, alt_first, cfg["ana_pts"], set(main["combos"]), ana_obj)

    return main, ana, is_strong


def formations_to_picks(ev_df: pd.DataFrame, main: dict | None, ana: dict | None) -> pd.DataFrame:
    """ログ保存用: フォーメーションを1点ずつの行に展開"""
    cat = {}
    for form, name in [(main, "本線"), (ana, "穴目")]:
        if form:
            for c in form["combos"]:
                cat.setdefault(c, name)
    picks = ev_df[ev_df["買い目"].isin(cat)].copy()
    picks["区分"] = picks["買い目"].map(cat)
    return picks.reset_index(drop=True)
