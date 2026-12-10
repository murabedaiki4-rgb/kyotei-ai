import os
import re
import json
import glob
import sys
import traceback
import time
import pickle
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd

from scraper import JCD_MAP, fetch_soup, get_racelist, get_beforeinfo, get_odds3t
from train import get_daily_schedule_fast
from predictor import BET_CONFIG, check_model_bundle, predict_trifecta_ev, build_formations, formations_to_picks
from logger import (
    get_today_active_venues,
    get_existing_prediction,
    save_predictions,
    save_race_info,
    settle_results,
    archive_old_logs,
)

JST = ZoneInfo("Asia/Tokyo")
MODEL_PATH = "kyotei_lgb_model.pkl"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCK_PATH = "auto_bot.lock"   # 二重起動防止用
LOG_DIR = "bot_logs"          # 動作記録（日付ごと）
SCHED_DIR = "schedule_cache"  # 番組表（締切時刻）を1日1回だけ取得して保存
STATS_DIR = "racer_stats"     # 選手ごとの「外コース(4〜6)からの1着回数」を1日1回集計して保存
LOCK_STALE_SEC = 600          # 10分以上残っているロックは異常終了の残骸とみなす
EXHIBITION_WAIT_UNTIL_MIN = 8.0   # 展示が出るのを待つのは締切この分前まで（過ぎたら展示なしで確定）。遅くとも締切7〜8分前に確定


class _Tee:
    """画面とログファイルの両方に出力する"""
    def __init__(self, *streams):
        self.streams = [s for s in streams if s is not None]

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
                s.flush()
            except Exception:
                pass

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass


def _acquire_lock() -> bool:
    try:
        fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        if time.time() - os.path.getmtime(LOCK_PATH) > LOCK_STALE_SEC:
            os.remove(LOCK_PATH)
            return _acquire_lock()
        return False


def _release_lock():
    try:
        os.remove(LOCK_PATH)
    except OSError:
        pass

def load_schedule(hd: str) -> dict[str, dict[int, str]]:
    """その日の全場の締切時刻 {jcd: {R: "HH:MM"}}。
    番組表ファイルの展開は遅いので、1日1回だけ取得してファイルに保存する。"""
    path = os.path.join(SCHED_DIR, f"{hd}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return {j: {int(r): t for r, t in d.items()} for j, d in json.load(f).items()}
    sched: dict[str, dict[int, str]] = {}
    for item in get_daily_schedule_fast(hd):
        j = str(item.get("jcd", "")).zfill(2)
        r = int(item.get("R", 0))
        t = str(item.get("締切時刻", "")).strip()
        if 1 <= r <= 12 and re.match(r"^[0-2]?\d:[0-5]\d$", t):
            sched.setdefault(j, {})[r] = t.zfill(5)
    if sched:
        os.makedirs(SCHED_DIR, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(sched, f, ensure_ascii=False)
    return sched


def load_racer_stats(hd: str) -> dict:
    """選手(登録番号)ごとの成績を history_cache（過去のレース結果）から1日1回だけ集計して保存する。
      "outer":  {登録番号: (4〜6コースからの1着回数, 4〜6コースの出走回数)}   … 外の伸びの判定用
      "course": {登録番号: {コース: (出走, 1着, 2連対, 3連対)}}                … 判断材料の表示用
    朝の最初の起動時に、直近3日分の結果も history_cache に追加する。"""
    path = os.path.join(STATS_DIR, f"{hd}_v2.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        return {
            "outer": {k: tuple(v) for k, v in raw.get("outer", {}).items()},
            "course": {k: {int(c): tuple(v) for c, v in d.items()} for k, d in raw.get("course", {}).items()},
        }

    from train import load_day, CACHE_DIR
    base = datetime.strptime(hd, "%Y%m%d")
    for d in range(1, 4):
        try:
            load_day(base - timedelta(days=d))
        except Exception as e:
            print(f"  -> 過去結果の取得に失敗 ({(base - timedelta(days=d)):%Y%m%d}): {e}")

    frames = []
    for fp in glob.glob(os.path.join(CACHE_DIR, "*.csv")):
        try:
            frames.append(pd.read_csv(fp, dtype={"登録番号": str}, usecols=["登録番号", "着順", "展示進入"]))
        except Exception:
            pass
    outer, course = {}, {}
    if frames:
        df = pd.concat(frames, ignore_index=True)
        df["展示進入"] = pd.to_numeric(df["展示進入"], errors="coerce")
        df = df.dropna(subset=["展示進入"])
        df["展示進入"] = df["展示進入"].astype(int)
        o = df[df["展示進入"] >= 4].groupby("登録番号")["着順"].agg(starts="size", wins=lambda x: int((x == 1).sum()))
        outer = {str(reg): (int(r["wins"]), int(r["starts"])) for reg, r in o.iterrows()}
        g = df.groupby(["登録番号", "展示進入"])["着順"].agg(
            starts="size",
            w1=lambda x: int((x == 1).sum()),
            w2=lambda x: int((x <= 2).sum()),
            w3=lambda x: int((x <= 3).sum()),
        )
        for (reg, c), r in g.iterrows():
            course.setdefault(str(reg), {})[int(c)] = (int(r["starts"]), int(r["w1"]), int(r["w2"]), int(r["w3"]))
    os.makedirs(STATS_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"outer": outer, "course": {k: {str(c): v for c, v in d.items()} for k, d in course.items()}},
                  f, ensure_ascii=False)
    print(f"  -> 選手のコース別成績を集計: {len(course)}人（{len(frames)}日分）")
    return {"outer": outer, "course": course}


def load_racer_profiles(hd: str, need: bool) -> dict | None:
    """AIの判断材料「選手の傾向」（平均ST・コース別成績・まくり/差しの勝率）を1日1回だけ作って保存する。
    race_history.csv（1年分）＋ それより新しい history_cache の日を使う。今日の結果は使わない"""
    if not need:
        return None
    path = os.path.join(STATS_DIR, f"{hd}_profiles.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    from train import DATA_CSV, CACHE_DIR, build_racer_profiles
    frames = []
    if os.path.exists(DATA_CSV):
        frames.append(pd.read_csv(DATA_CSV, dtype={"hd": str, "登録番号": str}))
    last = frames[0]["hd"].astype(str).max() if frames else "00000000"
    for fp in sorted(glob.glob(os.path.join(CACHE_DIR, "*.csv"))):
        day = os.path.basename(fp)[:8]
        if last < day < hd:
            d = pd.read_csv(fp, dtype={"hd": str, "登録番号": str})
            if "決まり手" in d.columns and "本番ST" in d.columns:
                frames.append(d)
    if not frames:
        return {}
    hist = pd.concat(frames, ignore_index=True)
    hist = hist[hist["hd"].astype(str) < hd]
    prof = build_racer_profiles(hist)
    os.makedirs(STATS_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(prof, f, ensure_ascii=False)
    print(f"  -> 選手の傾向を集計: {len(prof)}人（〜{hist['hd'].astype(str).max()}）")
    return prof


def build_race_info(boats_df: pd.DataFrame, before: dict, outer_record: dict,
                    course_stats: dict | None = None) -> list[dict]:
    """カードの下に出す判断材料（各艇）"""
    ex = (before or {}).get("ex_data") or {}
    has_ex = bool((before or {}).get("has_exhibition"))
    times = {int(b): d.get("展示タイム") for b, d in ex.items() if d.get("展示タイム")}
    order = {b: i + 1 for i, (b, _) in enumerate(sorted(times.items(), key=lambda kv: kv[1]))}
    out = []
    for _, r in boats_df.iterrows():
        b = int(r["枠番"])
        d = ex.get(b) or {}
        wins, starts = outer_record.get(b, (0, 0))
        c = d.get("展示進入") or b
        cs = ((course_stats or {}).get(str(r.get("登録番号", ""))) or {}).get(int(c)) if has_ex else None
        out.append({
            "コース成績": (None if not has_ex else
                       {"コース": int(c), "出走": cs[0], "1着": cs[1], "2連": cs[2], "3連": cs[3]}
                       if cs else {"コース": int(c), "出走": 0, "1着": 0, "2連": 0, "3連": 0}),
            "枠": b,
            "選手": str(r.get("選手名", "")),
            "級": str(r.get("級別", "")),
            "展示前": not has_ex,
            "進入": d.get("展示進入") if has_ex else None,
            "展示": d.get("展示タイム"),
            "展示順": order.get(b),
            "チルト": d.get("チルト") if has_ex else None,
            # 学習用に保存（画面には出さない）: 展示のスタート（フライングはマイナス）・登録番号・平均ST
            "展示ST": d.get("展示ST") if has_ex else None,
            "登録番号": str(r.get("登録番号", "")),
            "平均ST": (float(r.get("平均ST")) if pd.notna(r.get("平均ST")) else None) if "平均ST" in r else None,
            "外1着": int(wins),
            "外出走": int(starts),
            "勝率": r.get("全国勝率"),
            "モーター": r.get("モーター2連率"),
        })
    return out


def get_venue_deadlines(hd: str, jcd: str) -> dict[int, str]:
    """番組表に無かった場だけ、出走表ページから締切時刻を取る（予備）"""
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
    return deadlines

def run_auto_bot(max_diff_min: float = 13.0, min_diff_min: float = 1.0, force_test: bool = False):
    """締切 min_diff_min〜max_diff_min 分前のレースを予想・記録する。
    タスクスケジューラで1分おきに起動する前提。利用者が自分の予想の参考にできるよう、
    締切12〜13分前に確定させる（失敗しても次の起動でやり直し、最悪でも締切1分前までには出す）。"""
    now = datetime.now(JST)
    hd = now.strftime("%Y%m%d")
    print(f"[{now.strftime('%Y-%m-%d %H:%M:%S')} JST] 自動監視Bot起動 (hd={hd})")

    try:
        settled_cnt = settle_results()
        print(f"  -> 結果確定更新: {settled_cnt} レース")
    except Exception as e:
        print(f"  -> 結果確定エラー: {e}")

    # 1日1回：確定から60日たった記録を archive シートへ移す（スプレッドシートの容量対策）
    marker = os.path.join(STATS_DIR, f"archived_{hd}.txt")
    if not os.path.exists(marker):
        try:
            moved = archive_old_logs()
            os.makedirs(STATS_DIR, exist_ok=True)
            with open(marker, "w", encoding="utf-8") as f:
                f.write(str(moved))
            print(f"  -> 古い記録を保管シートへ移動: {moved} レース")
        except Exception as e:
            print(f"  -> 記録の保管エラー（次回の起動で再試行）: {e}")

    with open(MODEL_PATH, "rb") as f:
        model_bundle = pickle.load(f)
    check_model_bundle(model_bundle)

    schedule = load_schedule(hd)
    try:
        racer_stats = load_racer_stats(hd)
    except Exception as e:
        print(f"  -> 選手成績の集計エラー: {e}")
        racer_stats = {"outer": {}, "course": {}}
    outer_stats = racer_stats["outer"]
    from train import RACER_COLS
    try:
        profiles = load_racer_profiles(hd, any(c in model_bundle.get("features", []) for c in RACER_COLS))
    except Exception as e:
        print(f"  -> 選手の傾向の集計エラー（傾向なしで予想）: {e}")
        profiles = {}
    active_jcds = sorted(schedule.keys()) or get_today_active_venues(hd)
    print(f"  -> 本日開催場 ({len(active_jcds)}場): {[JCD_MAP.get(j, j) for j in active_jcds]}")

    recorded_races = 0

    for jcd in active_jcds:
        jcd_pad = str(jcd).zfill(2)
        venue_name = JCD_MAP.get(jcd_pad, jcd_pad)
        deadlines = schedule.get(jcd_pad) or get_venue_deadlines(hd, jcd_pad)
        if not deadlines:
            continue

        for rno in range(1, 13):
            dl_str = deadlines.get(rno)
            if not dl_str:
                continue

            hh, mm = map(int, dl_str.split(":"))
            now_i = datetime.now(JST)  # 処理中に時間が進むので毎回測り直す
            dl_dt = now_i.replace(hour=hh, minute=mm, second=0, microsecond=0)
            diff_min = (dl_dt - now_i).total_seconds() / 60.0

            if not force_test:
                # 締切13分前〜締切1分前までを対象にする（通常は13〜12分前に確定）
                if not (min_diff_min <= diff_min <= max_diff_min):
                    continue

            existing = get_existing_prediction(hd, jcd_pad, rno)
            if not existing.empty:
                continue

            try:
                # 先に直前情報を見て、展示航走の結果が出ているか確認する
                before = get_beforeinfo(hd, jcd_pad, rno)
                if not isinstance(before, dict):
                    before = {"ex_data": {}, "wind_speed": 2, "wave_height": 2, "has_exhibition": False}
                has_ex = bool(before.get("has_exhibition"))
                if not has_ex and diff_min > EXHIBITION_WAIT_UNTIL_MIN and not force_test:
                    print(f"  -> [展示待ち] {venue_name} {rno}R (締切 {dl_str}, 残り {diff_min:.1f}分)")
                    continue

                print(f"  -> [対象] {venue_name} {rno}R (締切 {dl_str}, 残り {diff_min:.2f}分) 予想生成中..."
                      + ("" if has_ex else " ※展示前のため展示なしで確定"))
                race = get_racelist(hd, jcd_pad, rno)
                if not race or race["boats"].empty:
                    continue

                odds_map = get_odds3t(hd, jcd_pad, rno)
                if not odds_map:
                    print("     3連単オッズ未取得 → AI確率のみでフォーメーションを作成")

                ev_df = predict_trifecta_ev(model_bundle, race["boats"], before, odds_map, jcd_pad, profiles=profiles)
                names = dict(zip(race["boats"]["枠番"].astype(int), race["boats"]["選手名"].astype(str)))
                outer_record = {int(b): outer_stats.get(str(reg), (0, 0))
                                for b, reg in zip(race["boats"]["枠番"], race["boats"]["登録番号"])}
                main_form, ana_form, info = build_formations(ev_df, BET_CONFIG, before_info=before,
                                                             names=names, outer_record=outer_record)
                if not main_form:
                    print("     フォーメーションを作成できませんでした")
                    continue
                picks_df = formations_to_picks(ev_df, main_form, ana_form, race_type=info["type"])
                print(f"     賭け金: 合計{int(picks_df['投資額'].sum()):,}円（厚め: " + ", ".join(f"{c} {v}円" for c, v in zip(picks_df["買い目"], picks_df["投資額"]) if v > 100) + "）")
                print(f"     [{info['type']}] 1着本命{info['p1']*100:.0f}% / 2着本命{info['p2_given_1']*100:.0f}%"
                      + (f" / 注目艇{info['focus']}号艇(チルト3度・外から1着{outer_record.get(info['focus'], (0, 0))[0]}回)" if info['focus'] else ""))
                print(f"     本線 {main_form['notation']}（{main_form['count']}点）: {main_form.get('comment', '')}")
                if ana_form:
                    print(f"     {ana_form.get('label', '穴目')} {ana_form['notation']}（{ana_form['count']}点・{ana_form.get('scenario', '')}"
                          f"・平均{ana_form.get('avg_odds', 0)}倍）: {ana_form.get('comment', '')}")
                saved = save_predictions(
                    hd=hd,
                    jcd=jcd_pad,
                    rno=rno,
                    picks_df=picks_df,
                    bet_unit=BET_CONFIG["bet_unit"],
                    force_overwrite=False
                )
                if saved:
                    try:
                        save_race_info(hd, jcd_pad, rno, build_race_info(race["boats"], before, outer_record,
                                                                         racer_stats["course"]))
                    except Exception as e:
                        print(f"     ⚠️ 判断材料の保存エラー: {e}")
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

BACKTEST_FLAG = "run_backtest.flag"     # このファイルがあると、夜に1回だけ backtest.py を裏で起動する
BACKTEST_START = (20, 50)               # 20:50以降（その日の最終レースの締切が過ぎてから）
BACKTEST_ARGS = ["--days", "25", "--stop-at", "07:00"]


def maybe_launch_backtest():
    """合図のファイル（run_backtest.flag）があり、21:30〜翌0時なら backtest.py を画面なしで起動する。
    起動したら合図のファイルを消すので、1回だけ動く。進み具合は bot_logs/backtest_日付.log"""
    if not os.path.exists(BACKTEST_FLAG):
        return
    now = datetime.now(JST)
    if (now.hour, now.minute) < BACKTEST_START:
        return
    import subprocess
    os.remove(BACKTEST_FLAG)
    log_path = os.path.join(LOG_DIR, f"backtest_{now:%Y%m%d}.log")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    with open(log_path, "a", encoding="utf-8") as lf:
        subprocess.Popen([sys.executable, "backtest.py", *BACKTEST_ARGS], cwd=BASE_DIR, stdout=lf,
                         stderr=subprocess.STDOUT, env=env,
                         creationflags=0x08000000 | 0x00000200)  # 画面を出さない・botとは別に動く
    print(f"  -> 検証（backtest.py）を裏で起動しました → {log_path}")


if __name__ == "__main__":
    os.chdir(BASE_DIR)
    os.makedirs(LOG_DIR, exist_ok=True)
    _log_f = open(os.path.join(LOG_DIR, f"bot_{datetime.now(JST):%Y%m%d}.log"), "a", encoding="utf-8")
    sys.stdout = sys.stderr = _Tee(sys.__stdout__, _log_f)

    if not _acquire_lock():
        print(f"[{datetime.now(JST):%H:%M:%S}] 前回の処理がまだ実行中のためスキップ")
        sys.exit(0)
    try:
        try:
            maybe_launch_backtest()
        except Exception as e:
            print(f"  -> 検証の起動に失敗: {e}")
        run_auto_bot()
    except Exception:
        print("❌ Botが異常終了しました")
        traceback.print_exc()
    finally:
        _release_lock()
        _log_f.close()