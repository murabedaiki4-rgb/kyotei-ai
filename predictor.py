"""予想ロジック（app.py と auto_bot.py の共通部分）

旧版からの主な変更点
1. 3連単確率を「温度付きPlackett-Luce」で計算（学習時に実際の3連単結果で較正済み）
2. モデル確率とオッズ（市場の見立て）を対数で混ぜて確率を補正
   → モデル単独の確率は大穴ほど過大評価になりやすく、EV>1 の買い目の多くが
     「モデルの誤差」になってしまうため。
3. フォーメーションは総当たり探索。レースを「1・2着鉄板／1着鉄板／通常」に分けて点数を変える。
   穴目は 差し・まくり・まくり差し・カドまくり・攻め流れBOX・外の伸び（チルト3度＋外から1着実績）・総合 の展開を
   すべて作って比べ、最も良いものを採用する。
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
    # --- レースのタイプ判定 ---
    "solid_first_prob": 0.60,     # 1着本命の確率がこれ以上なら「1着が硬い」
    "solid_second_prob": 0.45,    # 本命が1着のとき、2着本命の確率がこれ以上なら「2着も硬い」
    # --- タイプ別の点数 ---
    "pts_solid12": (2, 4),        # 1・2着とも硬い → 1-2着固定で絞る（穴目なし）
    "solid1_obj": "cover",         # 1着鉄板の本線の選び方: main＝確率と期待値を同じくらい / cover＝的中率重視 / all＝1-全-全
    "pts_solid1": (8, 12),        # 1着だけ硬い → 1着固定で2・3着を広げる（全部100円）。検証: 6点76.8%→8〜12点90.4%、1-全-全74.5%
    "main_pts": (4, 8),           # それ以外の本線
    "ana_enabled": False,         # 穴目を出すか（検証で回収率16〜50%と大きく負けたため停止中）
    "nerai_enabled": False,       # 狙い目を出すか（検証3,350レースで回収率71〜74%のため停止中）
    "ana_pts": (2, 4),            # 穴目（1着は1艇固定・4点まで）
    "ana_min_ev": 1.0,            # 穴目の最低平均期待値（これに届く良い穴目がなければ穴目は出さない）
    "nerai_pts": (3, 8),          # 狙い目（条件を満たすときだけ。穴目より点数を多めにできる）
    # --- 穴目の注目艇（伸び型の外枠） ---
    "tilt_threshold": 3.0,        # 今回のチルトがこれ以上（チルト3度）で…
    "outer_course_min": 4,        # …展示進入がこのコース以降で…
    "focus_min_outer_wins": 1,    # …過去の結果で4〜6コースからの1着がこの回数以上の選手だけ「注目艇」
    "focus_bonus": 1.3,           # 注目艇の展開は、モデルがチルトを知らない分だけ評価を上乗せ
    # --- 狙い目（オッズが付いているのに当たる確率も高い穴目）---
    "nerai_min_ev": 1.15,         # 平均期待値がこれ以上
    "nerai_min_prob": 0.10,       # 合成的中率がこれ以上
    "nerai_min_odds": 15.0,       # 買い目の平均オッズがこれ以上
    # --- 自分ルール①: 1の逃げ ＋ 人気薄の5・6号艇が3着 → 本線は 1-234-56 の6点だけ（1頭はほかに買わない）---
    "outer3_min_p1": 0.50,        # 1号艇の1着確率（AI）がこれ以上なら「逃げ優勢」
    "outer3_ratio": 1.50,         # 本番（締切7〜8分前のオッズ）で検証の3倍出ていたため 1.25→1.50 に厳しくした
    "_outer3_ratio_old": 1.25,         # 1-234-56 の6点の確率が、モデル÷オッズでこの倍率以上なら「人気薄なのにデータ的には来る」
    "outer3_min_prob": 0.06,      # 1-234-56 の6点のモデル確率の合計がこれ以上
    "outer3_each_ratio": 1.0,     # 5号艇・6号艇それぞれも、モデル÷オッズがこれ以上（片方だけ売れすぎは除く）
    "outer3_other_head_min": 0.20,  # 1以外の艇の1着確率がこれ以上なら、その艇が頭の穴目も買う
    # --- 自分ルール②: 1-2が圧倒的人気、2-1も同じくらい売れている → 本線を 1-全-2 と 2-1-全 の2行に ---
    "sashi_min_share": 0.15,      # 1-2（2連単）の市場確率がこれ以上で、しかも全2連単で1番人気
    "sashi_ratio": 0.60,          # 2-1 の市場確率が 1-2 の0.6〜1/0.6倍なら「同じくらい売れている」
    "bet_unit": 100,
    # --- 荒れそうなレース: 4艇BOX（24点・全部100円。このときだけ1レース2,000円を超えてよい）---
    "box4_enabled": False,        # 検証3,350レースで回収率75%のため停止
    "box4_max_p1": 0.35,          # 1着の一番手の確率（AI）がこれ未満なら「荒れそう」
    "box4_min_odds": 15.0,        # BOXの24目すべてのオッズがこれを超えるときだけBOX（オッズがなければBOXにしない）
    # --- 信頼度（レースごと・高/中/低）。買い目は変えず、ラベルを付けるだけ ---
    #   期待回収率 = このレースの買い目を、この賭け金で買ったときの AI確率×オッズ の加重平均
    "conf_high_er": 1.00,         # 期待回収率がこれ以上 → 高
    "conf_low_er": 0.85,          # これ未満 → 低
    "conf_high_types": ["1-234-56", "1・2着鉄板"],   # 検証で強かったレースタイプ → 高
    "conf_low_types": ["2差し警戒"],                  # 検証で弱かったレースタイプ → 低
    # --- 賭け金の配分（1レースの上限の中で、どれが当たってもトリガミにならないように）---
    "race_budget": 2000,          # 1レースの上限（円）
    "gami_margin": 1.10,          # 払戻がレース合計のこの倍率以上になるように（締切までのオッズ下落に備えて1割の余裕）
    "stake_ev_min": 99.0,         # 予算が余っても期待値で上乗せしない（人気薄に厚張りになるため停止。1.0で再開）
    "stake_max_per_combo": 1000,  # 1点あたりの上限（円）
}


def race_confidence(picks: pd.DataFrame, race_type: str, cfg: dict = BET_CONFIG) -> str:
    """レースの信頼度（高・中・低）。検証で弱いレースタイプは低、強いタイプは高。
    それ以外は「期待回収率」（AI確率×オッズを賭け金で加重平均）で決める。オッズがなければ中"""
    if race_type in cfg["conf_low_types"]:
        return "低"
    if race_type in cfg["conf_high_types"]:
        return "高"
    odds = pd.to_numeric(picks["直前オッズ"], errors="coerce").fillna(0)
    if not (odds > 0).all():
        return "中"
    p = pd.to_numeric(picks["AI的中確率(%)"], errors="coerce").fillna(0) / 100
    stake = pd.to_numeric(picks.get("投資額", pd.Series(100, index=picks.index)), errors="coerce").fillna(100)
    er = float((p * odds * stake).sum() / max(stake.sum(), 1))
    if er >= cfg["conf_high_er"]:
        return "高"
    if er < cfg["conf_low_er"]:
        return "低"
    return "中"


def allocate_stakes(picks: pd.DataFrame, cfg: dict = BET_CONFIG) -> pd.Series:
    """1点ごとの賭け金（100円単位）を、直前オッズを見て決める。
    1) 全部の買い目に100円（見送りなし）
    2) 「賭け金 × オッズ ＜ レースの合計 × gami_margin」＝当たってもマイナスになる買い目に、
       当たりやすい（AI的中確率が高い）ものから100円ずつ足す。足すと合計も増えるので、
       全部がプラスになるか、上限（race_budget）に届くまで繰り返す
    3) 予算が残れば、期待値が stake_ev_min 以上の買い目に、どれが当たってもプラスのままの範囲で100円ずつ足す
    穴目・狙い目はオッズが高いので常に100円。配分を変えるのは本線だけ（トリガミの判定も本線の買い目で行う）
    オッズが安い買い目ばかりで、上限の中では全部をプラスにできないレースもある"""
    unit = int(cfg["bet_unit"])
    n = len(picks)
    if n == 0:
        return pd.Series(dtype=int)
    odds = [float(x or 0) for x in picks["直前オッズ"].tolist()]
    probs = [float(x or 0) for x in picks["AI的中確率(%)"].tolist()]
    evs = [float(x or 0) for x in picks["期待値(EV)"].tolist()]
    st_ = [unit] * n
    cats = picks["区分"].astype(str).tolist() if "区分" in picks.columns else ["本線"] * n
    if "レースタイプ" in picks.columns and picks["レースタイプ"].astype(str).isin(["1-234-56", "1着鉄板", "混戦BOX"]).any():
        # 1-234-56 と 1着鉄板 のレースは全部100円（検証で、配分すると回収率が下がったため）
        return pd.Series(st_, index=picks.index)
    adj = [k for k in range(n) if cats[k] == "本線"]  # 金額を動かすのは本線だけ
    if not all(o > 0 for o in odds):  # オッズが取れていないときは全部100円
        return pd.Series(st_, index=picks.index)
    budget = max(int(cfg["race_budget"]), n * unit)
    cap = int(cfg["stake_max_per_combo"])
    margin = float(cfg["gami_margin"])

    def gami(k, total):
        return st_[k] * odds[k] < total * margin

    # 2) トリガミ解消
    while True:
        total = sum(st_)
        bad = [k for k in adj if gami(k, total) and st_[k] + unit <= cap]
        if not bad or total + unit > budget:
            break
        k = max(bad, key=lambda x: probs[x])
        st_[k] += unit

    # 3) 余った予算で期待値の高い買い目を厚く（全部プラスのまま）
    total = sum(st_)
    if not any(gami(k, total) for k in adj):
        while total + unit <= budget:
            cands = [k for k in adj if evs[k] >= cfg["stake_ev_min"] and st_[k] + unit <= cap]
            ok = []
            for k in cands:
                st_[k] += unit
                if not any(gami(x, total + unit) for x in adj):
                    ok.append(k)
                st_[k] -= unit
            if not ok:
                break
            k = max(ok, key=lambda x: (evs[x] - 1.0) / st_[x])
            st_[k] += unit
            total += unit
    return pd.Series(st_, index=picks.index)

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
                        cfg: dict = BET_CONFIG, profiles: dict | None = None) -> pd.DataFrame:
    check_model_bundle(model_bundle)
    feat_df = build_features(race_boats, before_info, jcd, profiles)
    cols = model_bundle.get("features", FEATURE_COLS)  # モデルが学習した特徴量だけ使う（旧モデルでも動く）
    scores = model_bundle["model"].predict(feat_df[cols])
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


def _j(bs) -> str:
    return "".join(str(x) for x in sorted(bs))


def _iter_structures(boats: list, g1_cands: list, allow_fold: bool = True):
    """買い方の候補を列挙する。
    (種類, 買い目リスト, 表記, 2着に来うる艇の集合, 情報)
      フォーメーション : 3-156-1456
      折り返し(1着固定): 3-156=4   … 3-1-4,3-4-1,3-5-4,3-4-5,3-6-4,3-4-6
      折り返し(1・2着) : 3=4-156   … 3-4-1,4-3-1,3-4-5,4-3-5,…"""
    g23 = _all_subsets(boats, 1, 5)
    for g1 in _all_subsets(g1_cands, 1, 2):
        for g2 in g23:
            # 2着に複数艇を置くならその艇は3着にも置く／1着に複数艇を置くならその艇は3着にも置く
            for g3 in g23:
                if len(g2) >= 2 and not set(g2) <= set(g3):
                    continue
                if len(g1) >= 2 and not set(g1) <= set(g3):
                    continue
                combos = [f"{x}-{y}-{z}" for x in g1 for y in g2 for z in g3 if len({x, y, z}) == 3]
                if combos:
                    yield ("formation", combos, f"{_j(g1)}-{_j(g2)}-{_j(g3)}", set(g2),
                           {"g1": sorted(g1), "g2": sorted(g2), "g3": sorted(g3)})
    if not allow_fold:
        return
    seen_w2 = set()
    for a in g1_cands:
        others = [x for x in boats if x != a]
        for b in others:
            rest = [x for x in others if x != b]
            for S in _all_subsets(rest, 1, 4):
                combos = [f"{a}-{x}-{b}" for x in S] + [f"{a}-{b}-{x}" for x in S]
                yield ("fold1", combos, f"{a}-{_j(S)}={b}", set(S) | {b},
                       {"g1": [a], "g2": sorted(set(S) | {b}), "g3": sorted(set(S) | {b}),
                        "axis": b, "others": sorted(S)})
            # 2行の本線: 「a-S1-b」（bが3着）と「a-b-S2」（bが2着）で相手を変える。例: 1-234-5 / 1-5-2346
            subs = _all_subsets(rest, 1, 4)
            for S1 in subs:
                for S2 in subs:
                    if set(S1) == set(S2):
                        continue  # 同じなら上の 3-156=4 と同じ
                    combos = [f"{a}-{x}-{b}" for x in S1] + [f"{a}-{b}-{x}" for x in S2]
                    yield ("fold1x", combos, f"{a}-{_j(S1)}-{b} / {a}-{b}-{_j(S2)}", set(S1) | {b},
                           {"g1": [a], "g2": sorted(set(S1) | {b}), "g3": sorted(set(S2) | {b}),
                            "axis": b, "others": sorted(set(S1) | set(S2))})
            # 1・2着の裏表は、2艇とも1着候補のときだけ（1着候補でない艇を1着にしない）
            if b not in g1_cands:
                continue
            key = frozenset((a, b))
            if key in seen_w2:
                continue
            seen_w2.add(key)
            for S in _all_subsets(rest, 1, 4):
                combos = [f"{a}-{b}-{x}" for x in S] + [f"{b}-{a}-{x}" for x in S]
                yield ("fold12", combos, f"{min(a, b)}={max(a, b)}-{_j(S)}", {a, b},
                       {"g1": sorted([a, b]), "g2": sorted([a, b]), "g3": sorted(S)})


def _search_formation(lookup: dict, boats: list, g1_cands: list, pts_range: tuple,
                      exclude: set, objective, require_g2: set | None = None,
                      allow_fold: bool = True) -> dict | None:
    """フォーメーション・折り返しを総当たりし、objective が最大の買い方を返す"""
    best, best_score = None, -float("inf")
    for kind, combos, notation, second_set, g in _iter_structures(boats, g1_cands, allow_fold):
        if require_g2 and not require_g2 <= second_set:
            continue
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
            best = dict(g, kind=kind, notation=notation, combos=combos, count=n,
                        sum_prob=round(sum_prob * 100, 2), avg_ev=round(avg_ev, 2))
    return best


def find_focus_boats(before_info: dict | None, cfg: dict = BET_CONFIG,
                     outer_record: dict | None = None) -> list[int]:
    """チルト3度で外コースに入り、しかも外コースから1着を取った実績がある選手の艇を探す。
    outer_record: {艇番: (4〜6コースからの1着回数, 4〜6コースの出走回数)}
    実績データが無いときは誰も注目艇にしない（チルトだけでは判断しない）。"""
    if not before_info or not outer_record:
        return []
    out = []
    for b, d in (before_info.get("ex_data") or {}).items():
        try:
            b = int(b)
            tilt = float(d.get("チルト") or 0.0)
            course = int(d.get("展示進入") or b)
        except (TypeError, ValueError):
            continue
        wins = (outer_record.get(b) or (0, 0))[0]
        if tilt >= cfg["tilt_threshold"] and course >= cfg["outer_course_min"] and wins >= cfg["focus_min_outer_wins"]:
            out.append((wins, tilt, b))
    return [b for _, _, b in sorted(out, reverse=True)]


def _course_map(before_info: dict | None, boats: list) -> dict[int, int]:
    """コース → 艇番（展示進入を使う。無ければ枠なり）"""
    cmap = {}
    ex = (before_info or {}).get("ex_data") or {}
    for b in boats:
        d = ex.get(b) or ex.get(str(b)) or {}
        try:
            c = int(d.get("展示進入") or b)
        except (TypeError, ValueError):
            c = b
        cmap.setdefault(c, b)
    for b in boats:  # 重複などで欠けたコースは枠なりで補う
        if b not in cmap.values():
            for c in range(1, 7):
                if c not in cmap:
                    cmap[c] = b
                    break
    return cmap


def _best_ana_scenario(lookup, boats, main, ranked, before_info, focus, has_odds, cfg) -> dict | None:
    """差し・まくり・まくり差し・カドまくり・攻め流れBOX・外の伸び・総合 の各展開を作って比べる。
    ・狙い目: 平均期待値・合成的中率・平均オッズの条件を満たす買い方（3〜8点、1着2艇やBOXも可）。あればこちらを優先
    ・穴目  : 1着1艇固定・4点まで、平均期待値が ana_min_ev 以上のものだけ
    どちらの条件にも届かなければ None（良い穴目がないレースでは出さない）"""
    if not has_odds:
        return None
    c = _course_map(before_info, boats)
    exclude = set(main["combos"])

    def obj_ana(bonus=1.0):
        def f(sum_prob, avg_ev, n):
            if avg_ev < cfg["ana_min_ev"]:
                return None
            return bonus * avg_ev * (sum_prob ** 0.3)
        return f

    def obj_nerai(bonus=1.0):
        def f(sum_prob, avg_ev, n):
            if avg_ev < cfg["nerai_min_ev"] or sum_prob < cfg["nerai_min_prob"]:
                return None
            return bonus * avg_ev * (sum_prob ** 0.3)
        return f

    def avg_odds(combos):
        vals = [lookup[x][1] for x in combos if lookup[x][1] > 0]
        return sum(vals) / len(vals) if vals else 0.0

    nerai, ana = [], []

    def add(name, g1, req=None, bonus=1.0):
        if not g1 or any(b is None for b in g1) or (req and any(b is None for b in req)):
            return
        rq = set(req) if req else None
        f = _search_formation(lookup, boats, g1, cfg["nerai_pts"], exclude, obj_nerai(bonus), rq)
        if f and avg_odds(f["combos"]) >= cfg["nerai_min_odds"]:
            f = dict(f, first=g1[0] if len(g1) == 1 else None, req=req[0] if req else None)
            nerai.append((obj_nerai(bonus)(f["sum_prob"] / 100, f["avg_ev"], f["count"]), name, f))
        for a in g1:  # 穴目は1着1艇固定
            f = _search_formation(lookup, boats, [a], cfg["ana_pts"], exclude, obj_ana(bonus), rq)
            if f:
                f = dict(f, first=a, req=req[0] if req else None)
                ana.append((obj_ana(bonus)(f["sum_prob"] / 100, f["avg_ev"], f["count"]), name, f))

    add("差し", [c.get(2)], [c.get(1)])
    add("まくり", [c.get(3)], [c.get(4)])
    add("まくり差し", [c.get(3)], [c.get(1)])
    add("まくり差し", [c.get(4)], [c.get(1)])
    add("カドまくり", [c.get(4)], [c.get(5)])
    if focus:
        add("外の伸び", [focus[0]], None, cfg["focus_bonus"])
    alt_first = [b for b in ranked if b not in main["g1"]][:3]
    add("総合", alt_first)

    # 2・3コースが攻めて流れる → 1・4・5コースのBOX（1着が複数なので狙い目のときだけ）
    box = [c.get(1), c.get(4), c.get(5)]
    if all(b is not None for b in box):
        combos = [f"{x}-{y}-{z}" for x in box for y in box for z in box if len({x, y, z}) == 3]
        if all(cb in lookup and cb not in exclude for cb in combos):
            probs = [lookup[cb][0] for cb in combos]
            avg_ev = sum(lookup[cb][0] * lookup[cb][1] for cb in combos) / len(combos)
            sc = obj_nerai()(sum(probs), avg_ev, len(combos))
            if sc is not None and avg_odds(combos) >= cfg["nerai_min_odds"]:
                g = sorted(box)
                nerai.append((sc, "攻め流れBOX", {
                    "g1": g, "g2": g, "g3": g, "combos": combos, "count": len(combos),
                    "kind": "box", "notation": f"{_j(g)}BOX",
                    "sum_prob": round(sum(probs) * 100, 2), "avg_ev": round(avg_ev, 2)}))

    if not cfg.get("ana_enabled", True):
        ana = []
    if not cfg.get("nerai_enabled", True):
        nerai = []
    pool, label = (nerai, "狙い目") if nerai else (ana, "穴目")
    if not pool:
        return None
    score, name, best = max(pool, key=lambda x: x[0])
    return dict(best, scenario=name, label=label)


def _kimarite(first: int, second_set: set, course_of: dict, c1_boat: int | None) -> str:
    """1着の艇のコースと2着の相手から決まり手を決める"""
    course = course_of.get(first, first)
    if course == 1:
        return "逃げ"
    if course == 2:
        return "差し"
    with_c1 = c1_boat is not None and c1_boat in second_set
    if course == 3:
        return "まくり差し" if with_c1 else "まくり"
    if course == 4:
        return "まくり差し" if with_c1 else "カドまくり"
    return "まくり差し" if with_c1 else "差し"


def make_comments(main: dict | None, ana: dict | None, info: dict, before_info: dict | None,
                  names: dict | None, boats: list, outer_record: dict | None = None) -> None:
    """買い目の下に出す展開予想（決まり手入りのひとこと）を main / ana に書き込む"""
    names = names or {}
    cmap = _course_map(before_info, boats)          # コース → 艇
    course_of = {b: c for c, b in cmap.items()}    # 艇 → コース
    c1 = cmap.get(1)

    def nm(b) -> str:
        full = str(names.get(b, "")).replace("\u3000", " ").strip()
        sur = full.split()[0] if full else ""
        return f"{b}号艇の{sur}" if sur else f"{b}号艇"

    if main:
        firsts = main["g1"]
        a = firsts[0] if len(firsts) == 1 else None
        if info.get("type") == "混戦BOX":
            main["comment"] = f"混戦模様！{'・'.join(str(b) for b in main['g1'])}号艇の4艇で、順番はどれでも的中"
        elif main.get("kind") == "outer3":
            main["comment"] = f"{nm(1)}の逃げ！2着は2・3・4号艇、人気薄の5・6号艇が3着に粘る"
        elif main.get("kind") == "sashi_ura":
            main["comment"] = (f"1-2が売れすぎ！{nm(1)}の逃げなら{nm(2)}は3着まで、"
                               f"{nm(2)}の差しが決まる2-1も本線で押さえる")
        elif info.get("type") == "1・2着鉄板":
            a, b = main["g1"][0], main["g2"][0]
            main["comment"] = f"{nm(a)}の{_kimarite(a, {b}, course_of, c1)}一択！2着は{nm(b)}がしっかり続く"
        elif info.get("type") == "1着鉄板":
            main["comment"] = f"{nm(a)}の{_kimarite(a, set(main['g2']), course_of, c1)}は堅い！2・3着は混戦なので手広く"
        elif a is not None and main.get("kind") == "fold1":
            k = _kimarite(a, set(main["g2"]), course_of, c1)
            main["comment"] = f"{nm(a)}の{k}が本線！{nm(main['axis'])}が2・3着に残る"
        elif a is not None:
            k = _kimarite(a, set(main["g2"]), course_of, c1)
            main["comment"] = f"{nm(a)}の{k}が本線！相手は{'・'.join(map(str, main['g2']))}号艇"
        else:
            x, y = sorted(firsts, key=lambda b: course_of.get(b, b))
            kx = _kimarite(x, set(main["g2"]), course_of, c1)
            ky = _kimarite(y, set(main["g2"]), course_of, c1)
            main["comment"] = f"{nm(x)}の{kx}が本線、{nm(y)}の{ky}も十分"

    if ana:
        sc = ana.get("scenario", "")
        f = ana.get("first")
        r = ana.get("req")
        if sc == "攻め流れBOX":
            ana["comment"] = "2・3コースが攻めて流れる展開！残った1・4・5コースで決着の波乱"
        elif f is None:
            fs = sorted(ana["g1"], key=lambda b: course_of.get(b, b))
            parts = [f"{nm(b)}の{_kimarite(b, set(ana['g2']), course_of, c1)}" for b in fs]
            ana["comment"] = "か".join(parts) + "で波乱！"
        elif sc == "差し":
            ana["comment"] = f"{nm(f)}の差しが決まれば波乱！"
        elif sc == "まくり":
            ana["comment"] = f"{nm(f)}のまくり一撃！" + (f"{nm(r)}がついてくる" if r else "")
        elif sc == "まくり差し":
            ana["comment"] = f"{nm(f)}のまくり差しがズバッと決まる展開"
        elif sc == "カドまくり":
            ana["comment"] = f"カドから{nm(f)}が一気にまくる！" + (f"{nm(r)}が続く" if r else "")
        elif sc == "外の伸び":
            wins = (outer_record or {}).get(f, (0, 0))[0]
            ana["comment"] = (f"チルト3度の{nm(f)}が伸びて{_kimarite(f, set(ana['g2']), course_of, c1)}！"
                              f"（外コースから1着{wins}回の実績）")
        else:
            ana["comment"] = f"{nm(f)}の{_kimarite(f, set(ana['g2']), course_of, c1)}で波乱！"


def _notation_of(combos: list) -> str:
    """買い目の集合を表記にする。1つのフォーメーションで書ければ '1-234-56'、
    書けなければ3着ごとに分けて '1-234-5 / 1-34-6' のように複数行（' / ' 区切り）"""
    cs = sorted(set(combos))
    trip = [tuple(int(x) for x in c.split("-")) for c in cs]
    g1 = sorted({t[0] for t in trip}); g2 = sorted({t[1] for t in trip}); g3 = sorted({t[2] for t in trip})
    full = {f"{a}-{b}-{c}" for a in g1 for b in g2 for c in g3 if len({a, b, c}) == 3}
    if full == set(cs):
        return f"{_j(g1)}-{_j(g2)}-{_j(g3)}"
    lines = []
    for a in g1:
        for c in g3:
            mids = sorted({t[1] for t in trip if t[0] == a and t[2] == c})
            if mids:
                lines.append(f"{a}-{_j(mids)}-{c}")
    return " / ".join(lines)


def _form_from_combos(combos: list, lookup: dict, notation: str | None = None, kind: str = "multi") -> dict:
    probs = [lookup[c][0] for c in combos]
    evs = [lookup[c][0] * lookup[c][1] for c in combos]
    return {
        "g1": sorted({int(c.split("-")[0]) for c in combos}),
        "g2": sorted({int(c.split("-")[1]) for c in combos}),
        "g3": sorted({int(c.split("-")[2]) for c in combos}),
        "kind": kind, "notation": notation or _notation_of(combos), "combos": list(combos),
        "count": len(combos), "sum_prob": round(sum(probs) * 100, 2),
        "avg_ev": round(sum(evs) / len(evs), 2) if evs else 0.0,
    }


def _market_exacta(ev_df: pd.DataFrame) -> dict:
    """オッズから見た2連単（1着-2着）の人気 {(1着,2着): 市場確率}"""
    q = ev_df["市場確率(%)"] / 100.0
    parts = ev_df["買い目"].str.split("-")
    key = parts.str[0] + "-" + parts.str[1]
    s = q.groupby(key).sum()
    return {tuple(int(x) for x in k.split("-")): float(v) for k, v in s.items()}


def _rule_sashi_ura(ev_df, lookup, boats, has_odds, cfg) -> dict | None:
    """自分ルール②: 1-2が圧倒的人気なのに 2-1 も同じくらい売れている（＝2の差しが決まりそう）
    → 本線を「1-全-2」と「2-1-全」の2行にする"""
    if not has_odds or 1 not in boats or 2 not in boats:
        return None
    ex = _market_exacta(ev_df)
    if not ex:
        return None
    m12, m21 = ex.get((1, 2), 0.0), ex.get((2, 1), 0.0)
    top_other = max((v for k, v in ex.items() if k != (2, 1)), default=0.0)
    if (m12 < cfg["sashi_min_share"] or m12 < top_other
            or not (cfg["sashi_ratio"] * m12 <= m21 <= m12 / cfg["sashi_ratio"])):
        return None
    others = [b for b in boats if b not in (1, 2)]
    line1 = [f"1-{x}-2" for x in others]
    line2 = [f"2-1-{x}" for x in others]
    combos = [c for c in line1 + line2 if c in lookup]
    if len(combos) != len(line1) + len(line2):
        return None
    notation = f"1-{_j(others)}-2 / 2-1-{_j(others)}"
    f = _form_from_combos(combos, lookup, notation, kind="sashi_ura")
    f["m12"], f["m21"] = round(m12, 3), round(m21, 3)
    return f


def _rule_outer3(ev_df, lookup, boats, has_odds, cfg) -> dict | None:
    """自分ルール①: 1の逃げが優勢で、5・6号艇は人気薄なのにデータ的には3着に来そうなとき
    → 本線を 1-234-56 の6点ちょうどにする（形は崩さない・1頭はこれ以外買わない）"""
    if not has_odds or any(b not in boats for b in range(1, 7)):
        return None
    p = ev_df["AI的中確率(%)"] / 100.0
    first = ev_df["買い目"].str.split("-").str[0].astype(int)
    if float(p[first == 1].sum()) < cfg["outer3_min_p1"]:
        return None
    combos = [f"1-{m}-{t}" for m in (2, 3, 4) for t in (5, 6)]
    if any(c not in lookup for c in combos):
        return None
    pm = dict(zip(ev_df["買い目"], ev_df["モデル確率(%)"] / 100.0))
    qm = dict(zip(ev_df["買い目"], ev_df["市場確率(%)"] / 100.0))
    mp, mq = sum(pm.get(c, 0.0) for c in combos), sum(qm.get(c, 0.0) for c in combos)
    if mq <= 0 or mp < cfg["outer3_min_prob"] or mp / mq < cfg["outer3_ratio"]:
        return None
    for t in (5, 6):
        cs = [c for c in combos if c.endswith(f"-{t}")]
        a, b = sum(pm.get(c, 0.0) for c in cs), sum(qm.get(c, 0.0) for c in cs)
        if b <= 0 or a / b < cfg["outer3_each_ratio"]:
            return None
    f = _form_from_combos(combos, lookup, notation="1-234-56", kind="outer3")
    f["ratio"] = round(mp / mq, 2)
    return f


def build_formations(ev_df: pd.DataFrame, cfg: dict = BET_CONFIG,
                     before_info: dict | None = None, names: dict | None = None,
                     outer_record: dict | None = None) -> tuple[dict | None, dict | None, dict]:
    """本線フォーメーション（必ず出す）と穴目フォーメーション（条件付き）を作る。
    戻り値: (本線, 穴目 or None, 情報 {"type": レースのタイプ, "focus": 注目艇, ...})

    レースのタイプ
      1・2着鉄板 : 1着・2着とも硬い → 1-2着固定で 2〜4点、穴目なし
      1着鉄板    : 1着は硬いが2・3着は混戦 → 1着固定で本線 6〜10点、穴目なし
      通常       : 本線 4〜8点 ＋ 穴目
    チルト3度で外コースに入り、外コースから1着を取った実績がある選手（注目艇）がいる場合は、
    本線が硬くても「通常」とし、その艇1着の展開も穴目の候補に入れる（モデルはチルトを学習していないため）。"""
    info = {"type": "通常", "focus": None, "p1": 0.0, "p2_given_1": 0.0}
    if ev_df is None or ev_df.empty:
        return None, None, info

    lookup = {r["買い目"]: (r["AI的中確率(%)"] / 100.0, r["直前オッズ"]) for _, r in ev_df.iterrows()}
    has_odds = (ev_df["直前オッズ"] > 0).sum() >= 20
    if has_odds:
        lookup = {c: v for c, v in lookup.items() if v[1] > 0}

    parts = ev_df["買い目"].str.split("-")
    first = parts.str[0].astype(int)
    second = parts.str[1].astype(int)
    p = ev_df["AI的中確率(%)"] / 100.0
    win_prob = p.groupby(first).sum().sort_values(ascending=False)
    ranked = [int(b) for b in win_prob.index]
    boats = sorted({int(x) for c in lookup for x in c.split("-")})

    top1 = ranked[0]
    p1 = float(win_prob.iloc[0])
    exacta = p[first == top1].groupby(second[first == top1]).sum().sort_values(ascending=False)
    top2 = int(exacta.index[0])
    p2_given_1 = float(exacta.iloc[0] / p1) if p1 > 0 else 0.0
    focus = [b for b in find_focus_boats(before_info, cfg, outer_record) if b in boats and b != top1]
    info.update({"p1": round(p1, 3), "p2_given_1": round(p2_given_1, 3), "focus": focus[0] if focus else None})

    def main_obj(sum_prob, avg_ev, n):
        if not has_odds:
            return sum_prob - 0.01 * n
        return avg_ev * (sum_prob ** 0.5)

    def cover_obj(sum_prob, avg_ev, n):
        # 本線を広げるタイプは的中率重視（期待値も加味）
        if not has_odds:
            return sum_prob
        return sum_prob * (avg_ev ** 0.5)

    main = None
    # 荒れそう（1着の一番手でも35%未満）→ AIの1着確率の上位4艇でBOX（24点・各100円）
    if cfg.get("box4_enabled") and p1 < cfg["box4_max_p1"] and len(ranked) >= 4:
        top4 = sorted(ranked[:4])
        combos = [f"{x}-{y}-{z}" for x in top4 for y in top4 for z in top4 if len({x, y, z}) == 3]
        min_odds = cfg.get("box4_min_odds", 0)
        odds_ok = (min_odds <= 0) or (has_odds and all(c in lookup and lookup[c][1] > min_odds for c in combos))
        if all(c in lookup for c in combos) and odds_ok:
            main = _form_from_combos(combos, lookup, notation=f"{_j(top4)}BOX", kind="box")
            main.update({"g1": top4, "g2": top4, "g3": top4})
            info["type"] = "混戦BOX"
    # 自分ルール①: 1の逃げ優勢＋人気薄の5・6号艇が3着に来そう → 本線は 1-234-56 の6点だけ
    outer3 = _rule_outer3(ev_df, lookup, boats, has_odds, cfg) if main is None else None
    if outer3:
        main = outer3
        info["type"] = "1-234-56"
        info["outer3"] = outer3["ratio"]
    # 自分ルール②: 1-2が圧倒的人気で 2-1 も売れている → 本線は 1-全-2 と 2-1-全 の2行
    sashi = _rule_sashi_ura(ev_df, lookup, boats, has_odds, cfg) if main is None else None
    if sashi:
        main = sashi
        info["type"] = "2差し警戒"
    if main is None and not focus and p1 >= cfg["solid_first_prob"]:
        if p2_given_1 >= cfg["solid_second_prob"]:
            # 1-2着固定（2着は本命1艇、3着を流す）
            sub = {c: v for c, v in lookup.items() if c.startswith(f"{top1}-{top2}-")}
            main = _search_formation(sub, boats, [top1], cfg["pts_solid12"], set(), main_obj)
            if main:
                info["type"] = "1・2着鉄板"
        if main is None:
            # 的中率だけでなく期待値も同じくらい重く見て選ぶ（安い組み合わせばかりにならないように）
            mode = cfg.get("solid1_obj", "main")
            if mode == "all":
                combos = [c for c in lookup if c.startswith(f"{top1}-")]
                main = _form_from_combos(combos, lookup, notation=f"{top1}-全-全", kind="formation")
            else:
                main = _search_formation(lookup, boats, [top1], cfg["pts_solid1"], set(),
                                         cover_obj if mode == "cover" else main_obj)
            if main:
                info["type"] = "1着鉄板"
    if main is None:
        main = _search_formation(lookup, boats, ranked[:2], cfg["main_pts"], set(), main_obj)
        info["type"] = "通常"
    if main is None:  # 念のため点数条件を緩めて必ず出す
        main = _search_formation(lookup, boats, ranked[:2], (1, 12), set(), main_obj)

    ana = None
    if main and info["type"] in ("通常", "2差し警戒"):
        ana = _best_ana_scenario(lookup, boats, main, ranked, before_info, focus, has_odds, cfg)
    elif main and info["type"] == "1-234-56":
        # 基本は1-234-56だけ。1以外で1着の確率が高い艇がいるときだけ、その艇が頭の穴目を足す（1頭は買わない）
        strong = [b for b in ranked if b != 1 and float(win_prob.get(b, 0.0)) >= cfg["outer3_other_head_min"]][:2]
        if strong and has_odds and cfg.get("ana_enabled", True):
            def ana_obj(sum_prob, avg_ev, n):
                if avg_ev < cfg["ana_min_ev"]:
                    return None
                return avg_ev * (sum_prob ** 0.3)
            best = None
            for a in strong:  # 穴目と同じく1着1艇固定・4点まで
                f = _search_formation(lookup, boats, [a], cfg["ana_pts"], set(main["combos"]), ana_obj)
                if f and (best is None or ana_obj(f["sum_prob"] / 100, f["avg_ev"], 0) > ana_obj(best["sum_prob"] / 100, best["avg_ev"], 0)):
                    best = f
            if best:
                ana = dict(best, scenario="総合", first=best["g1"][0], req=None, label="穴目")
    if main:
        if ana:
            info["scenario"] = ana["scenario"]
            odds_vals = [lookup[c][1] for c in ana["combos"] if lookup[c][1] > 0]
            ana["avg_odds"] = round(sum(odds_vals) / len(odds_vals), 1) if odds_vals else 0.0
            ana.setdefault("label", "穴目")

    make_comments(main, ana, info, before_info, names, boats, outer_record)
    if ana and ana.get("label") == "狙い目" and ana.get("comment"):
        ana["comment"] = "妙味あり！" + ana["comment"]
    return main, ana, info


def formations_to_picks(ev_df: pd.DataFrame, main: dict | None, ana: dict | None,
                        race_type: str = "") -> pd.DataFrame:
    """ログ保存用: 買い方を1点ずつの行に展開（表記と展開予想も各行に持たせる）"""
    cat, note, comment = {}, {}, {}
    base = ana.get("label", "穴目") if ana else "穴目"
    ana_name = f"{base}（{ana['scenario']}）" if ana and ana.get("scenario") else base
    for form, name in [(main, "本線"), (ana, ana_name)]:
        if form:
            for c in form["combos"]:
                if c not in cat:
                    cat[c] = name
                    note[c] = form.get("notation", "")
                    comment[c] = form.get("comment", "")
    picks = ev_df[ev_df["買い目"].isin(cat)].copy()
    picks["区分"] = picks["買い目"].map(cat)
    picks["買い目表記"] = picks["買い目"].map(note)
    picks["展開予想"] = picks["買い目"].map(comment)
    picks["レースタイプ"] = race_type
    picks["投資額"] = allocate_stakes(picks)
    picks["信頼度"] = race_confidence(picks, race_type)
    return picks.reset_index(drop=True)
