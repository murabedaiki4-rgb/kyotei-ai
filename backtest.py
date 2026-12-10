"""
過去レースで「今の設定のまま買っていたら」を再現する検証スクリプト

使い方（PowerShell で kyotei_ai フォルダから）:
    python backtest.py              # 直近14日（学習に使っていない期間）で検証
    python backtest.py --days 7     # 日数を変える
    python backtest.py --no-fetch   # オッズを新しく取らず、保存済みの分だけで検証（数十秒）

・出走表・展示・結果は history_cache/（1年分のデータ集めで保存済み）を使う
・オッズだけ公式サイトから取る（1秒に1ページ）。odds_cache/ に保存するので2回目からは取らない
・途中で止めても（Ctrl+C）、取れた分は保存されている。もう一度実行すると続きから取る

注意:
・過去のオッズは「確定オッズ」。実際のbotは締切7〜8分前のオッズで買うので、少しずれる
・展示進入は「本番の進入」で代用（ほぼ同じ）。チルトと選手のコース別成績は使わない
"""
import os
import sys
import json
import time
import pickle
import argparse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from train import (CACHE_DIR, DATA_CSV, FEATURE_COLS, RACER_COLS, add_race_features, trifecta_probs_from_scores,
                   add_racer_history_features)
from predictor import BET_CONFIG, market_probs, blend_probs, build_formations, formations_to_picks
from scraper import get_odds3t

MODEL_PATH = "kyotei_lgb_model.pkl"
ODDS_DIR = "odds_cache"
FETCH_INTERVAL_SEC = 1.0

# 同じ接続を使い回して少しでも速く（ページの取り方は scraper と同じ）
import requests
import scraper as _scraper
from bs4 import BeautifulSoup
_SESSION = requests.Session()


def _fetch_soup_session(url: str) -> BeautifulSoup:
    res = _SESSION.get(url, headers=_scraper.HEADERS, timeout=20)
    res.raise_for_status()
    return BeautifulSoup(res.content, "lxml")


_scraper.fetch_soup = _fetch_soup_session


# ------------------------------------------------------------------
# データ
# ------------------------------------------------------------------
def load_days(days: int, with_racer: bool = False) -> pd.DataFrame:
    if with_racer:
        # 選手の傾向は「そのレースより前の全成績」から作るので、1年分を読んで計算してから期間を切り出す
        hist = pd.read_csv(DATA_CSV, dtype={"hd": str, "登録番号": str})
        hist = add_racer_history_features(hist)
        since = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
        df = hist[hist["hd"].astype(str) >= since].copy()
        if df.empty:
            return df
        df["hd"] = df["hd"].astype(str)
        df["jcd"] = df["jcd"].astype(int)
        df["rno"] = df["rno"].astype(int)
        df["race_id"] = df["hd"] + "_" + df["jcd"].astype(str).str.zfill(2) + "_" + df["rno"].astype(str).str.zfill(2)
        df = df[df.groupby("race_id")["枠番"].transform("count") == 6]
        return df.sort_values(["hd", "jcd", "rno", "枠番"]).reset_index(drop=True)
    frames = []
    today = datetime.now()
    for d in range(1, days + 1):
        hd = (today - timedelta(days=d)).strftime("%Y%m%d")
        path = os.path.join(CACHE_DIR, f"{hd}.csv")
        if os.path.exists(path):
            frames.append(pd.read_csv(path, dtype={"hd": str, "登録番号": str}))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["hd"] = df["hd"].astype(str)
    df["jcd"] = df["jcd"].astype(int)
    df["rno"] = df["rno"].astype(int)
    df["race_id"] = df["hd"] + "_" + df["jcd"].astype(str).str.zfill(2) + "_" + df["rno"].astype(str).str.zfill(2)
    df = df[df.groupby("race_id")["枠番"].transform("count") == 6]
    return df.sort_values(["hd", "jcd", "rno", "枠番"]).reset_index(drop=True)


def odds_path(hd: str, jcd: int, rno: int) -> str:
    return os.path.join(ODDS_DIR, hd, f"{jcd:02d}_{rno:02d}.json")


def load_odds(hd: str, jcd: int, rno: int, fetch: bool) -> dict | None:
    path = odds_path(hd, jcd, rno)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    if not fetch:
        return None
    time.sleep(FETCH_INTERVAL_SEC)
    try:
        odds = get_odds3t(hd, f"{jcd:02d}", rno)
    except Exception as e:
        print(f"  オッズ取得失敗 {hd} {jcd:02d} {rno}R: {e}")
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(odds, f, ensure_ascii=False)
    return odds


# ------------------------------------------------------------------
# 1レース分の予想（auto_bot と同じ流れ。特徴量だけ過去データから作る）
# ------------------------------------------------------------------
def ev_table(bundle, race: pd.DataFrame, odds_map: dict, cfg: dict) -> pd.DataFrame:
    feat = add_race_features(race.copy())
    cols = bundle.get("features", FEATURE_COLS)
    for col in cols:
        feat[col] = pd.to_numeric(feat[col], errors="coerce").fillna(0.0).astype(float)
    scores = bundle["model"].predict(feat[cols])
    boats = [int(b) for b in feat["枠番"].tolist()]
    p_model, p_win = trifecta_probs_from_scores(boats, scores, bundle["temps"])
    odds_map = {c: float(o) for c, o in odds_map.items() if o and float(o) > 0}
    q = market_probs({c: o for c, o in odds_map.items() if c in p_model})
    p_final = blend_probs(p_model, q, cfg["model_weight"]) if len(q) >= 20 else p_model
    rows = []
    for combo, pm in p_model.items():
        p = p_final.get(combo, 0.0)
        odd = odds_map.get(combo, 0.0)
        rows.append({
            "買い目": combo, "AI的中確率(%)": round(p * 100, 2), "モデル確率(%)": round(pm * 100, 2),
            "市場確率(%)": round(q.get(combo, 0.0) * 100, 2), "直前オッズ": round(odd, 2),
            "期待値(EV)": round(p * odd, 2) if odd > 0 else 0.0,
            "1着AI確率(%)": round(p_win[int(combo.split("-")[0])] * 100, 2),
        })
    return pd.DataFrame(rows).sort_values("期待値(EV)", ascending=False).reset_index(drop=True)


def simulate(bundle, df: pd.DataFrame, odds_all: dict, cfg: dict) -> pd.DataFrame:
    """全レースの買い目と結果を1行1点で返す"""
    out = []
    for rid, race in df.groupby("race_id", sort=False):
        odds = odds_all.get(rid)
        if not odds or len(odds) < 100:
            continue
        r = race.sort_values("着順")
        top = r[r["着順"].isin([1, 2, 3])]
        if len(top) != 3:
            continue
        result = "-".join(str(int(b)) for b in top.sort_values("着順")["枠番"])
        ev_df = ev_table(bundle, race, odds, cfg)
        main, ana, info = build_formations(ev_df, cfg)
        picks = formations_to_picks(ev_df, main, ana, info.get("type", ""))
        if picks.empty:
            continue
        pay_rate = float(odds.get(result, 0.0))
        for _, p in picks.iterrows():
            hit = p["買い目"] == result
            out.append({
                "race_id": rid, "区分": str(p["区分"]).split("（")[0], "レースタイプ": info.get("type", ""),
                "信頼度": p.get("信頼度", ""),
                "買い目": p["買い目"], "投資額": int(p["投資額"]),
                "払戻": int(round(pay_rate * int(p["投資額"]))) if hit else 0,
                "払戻_100円": int(round(pay_rate * 100)) if hit else 0,
                "的中": hit, "オッズ": float(p["直前オッズ"]),
            })
    return pd.DataFrame(out)


# ------------------------------------------------------------------
# 集計
# ------------------------------------------------------------------
def summarize(res: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    def agg(g):
        races = g["race_id"].nunique()
        hit_races = g[g["的中"]]["race_id"].nunique()
        inv, pay = g["投資額"].sum(), g["払戻"].sum()
        inv100, pay100 = len(g) * 100, g["払戻_100円"].sum()
        return pd.Series({
            "レース数": races, "的中率%": round(hit_races / races * 100, 1) if races else 0,
            "投資額": inv, "払戻": pay, "回収率%": round(pay / inv * 100, 1) if inv else 0,
            "全部100円なら回収率%": round(pay100 / inv100 * 100, 1) if inv100 else 0,
        })
    if by is None:
        return agg(res).to_frame("全体").T
    return res.groupby(by).apply(agg).sort_values("レース数", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--model", default=MODEL_PATH, help="検証に使うモデル（例: kyotei_lgb_model_new.pkl）")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--variants", action="store_true", help="設定を変えた場合の比較もする（時間がかかる）")
    ap.add_argument("--set", action="append", default=[], metavar="項目=値",
                    help="設定を一時的に変えて検証（例: --set pts_solid1=8,12 --set solid1_obj=cover）。botの設定は変わらない")
    ap.add_argument("--stop-at", default="", help="この時刻(HH:MM)になったらオッズ取得をやめて検証に進む（例: 07:00）")
    ap.add_argument("--since", default="", help="この日付(YYYYMMDD)以降のレースだけで成績を出す（オッズの取得は全期間）")
    args = ap.parse_args()

    with open(args.model, "rb") as f:
        bundle = pickle.load(f)
    need_racer = any(c in bundle.get("features", []) for c in RACER_COLS)
    print(f"モデル: {args.model}（選手の傾向: {'あり' if need_racer else 'なし'}）")
    df = load_days(args.days, with_racer=need_racer)
    if df.empty:
        print("history_cache に該当期間のデータがありません。先に collect_bulk_history を実行してください。")
        return
    races = df[["race_id", "hd", "jcd", "rno"]].drop_duplicates()
    print(f"対象: {len(races)} レース（{races['hd'].min()}〜{races['hd'].max()}）")
    todo = 0
    if not args.no_fetch:
        todo = sum(not os.path.exists(odds_path(r.hd, r.jcd, r.rno)) for r in races.itertuples())
        print(f"オッズ未取得: {todo} レース。Ctrl+Cで中断しても続きから取れます")

    stop_at = None
    if args.stop_at:
        hh, mm = map(int, args.stop_at.split(":"))
        stop_at = datetime.now().replace(hour=hh, minute=mm, second=0, microsecond=0)
        if stop_at <= datetime.now():
            stop_at += timedelta(days=1)
        print(f"オッズの取得は {stop_at:%m/%d %H:%M} までで止めます")
    print(f"開始: {datetime.now():%m/%d %H:%M}")
    odds_all = {}
    t0, fetched = time.time(), 0
    try:
        for i, r in enumerate(races.itertuples(), 1):
            had = os.path.exists(odds_path(r.hd, r.jcd, r.rno))
            if stop_at and not had and datetime.now() >= stop_at:
                print(f"{stop_at:%H:%M} になったので、オッズの取得をやめて検証に進みます")
                args.no_fetch = True
            o = load_odds(r.hd, r.jcd, r.rno, fetch=not args.no_fetch)
            if o:
                odds_all[r.race_id] = o
            if not had and o:
                fetched += 1
                if fetched % 10 == 0:
                    per = (time.time() - t0) / fetched
                    rest = (todo - fetched) * per / 60
                    print(f"  オッズ取得 {fetched}/{todo}（1レース {per:.1f}秒・残り約{rest:.0f}分）")
    except KeyboardInterrupt:
        print("\n中断しました。取れた分だけで検証します。")
    if not odds_all:
        print("オッズが1件もありません。")
        return

    if args.since:
        odds_all = {k: v for k, v in odds_all.items() if k[:8] >= args.since}
        df = df[df["hd"] >= args.since]
        print(f"\n{args.since} 以降のレースだけで検証します")
    cfg = dict(BET_CONFIG)
    for kv in args.set:
        k, v = kv.split("=", 1)
        if "," in v:
            v = tuple(float(x) if "." in x else int(x) for x in v.split(","))
        elif v.lower() in ("true", "false"):
            v = v.lower() == "true"
        else:
            try:
                v = float(v) if "." in v else int(v)
            except ValueError:
                pass
        cfg[k] = v
        print(f"設定を一時的に変更: {k} = {v}")
    print(f"\n検証中...（オッズあり {len(odds_all)} レース）")
    res = simulate(bundle, df, odds_all, cfg)
    if res.empty:
        print("検証できるレースがありませんでした。")
        return
    pd.set_option("display.width", 200)
    pd.set_option("display.unicode.east_asian_width", True)
    print("\n=== 全体（今の設定） ===")
    print(summarize(res).to_string())
    print("\n=== 本線・穴目・狙い目 ===")
    print(summarize(res, "区分").to_string())
    print("\n=== レースタイプ ===")
    print(summarize(res, "レースタイプ").to_string())
    print("\n=== 信頼度 ===")
    print(summarize(res, "信頼度").to_string())
    print(f"終了: {datetime.now():%m/%d %H:%M}")

    res.to_csv("backtest_result.csv", index=False, encoding="utf-8-sig")
    print("\n1点ごとの結果を backtest_result.csv に保存しました。")
    if not args.variants:
        print("設定を変えた場合の比較は  python backtest.py --no-fetch --variants  で出せます（オッズは取り直しません）")
        return

    # 設定を変えたらどうなるか（オッズは保存済みなので取り直さない）
    print("\n=== 設定を変えた場合の全体回収率 ===")
    variants = {
        "今の設定": {},
        "AIの重み 0.4": {"model_weight": 0.4},
        "AIの重み 0.8": {"model_weight": 0.8},
        "穴目の最低EV 1.0": {"ana_min_ev": 1.0},
        "本線の点数を少なめ (3〜6)": {"main_pts": (3, 6), "pts_solid1": (4, 8)},
    }
    rows = []
    for name, ch in variants.items():
        cfg = dict(BET_CONFIG, **ch)
        r2 = res if not ch else simulate(bundle, df, odds_all, cfg)
        s = summarize(r2).iloc[0]
        rows.append({"設定": name, **s.to_dict()})
        print(f"  {name}: 回収率 {s['回収率%']}%")
    print(pd.DataFrame(rows).set_index("設定").to_string())


if __name__ == "__main__":
    main()
