#!/bin/bash
# さくらのVPS（Ubuntu 24.04）に競艇AIのBotを入れるスクリプト
#   使い方: kyotei_ai フォルダをサーバーのホームにコピーしてから
#           bash ~/kyotei_ai/deploy/setup_vps.sh
set -e
APP_DIR="$HOME/kyotei_ai"
cd "$APP_DIR"

echo "== 1/5 時刻を日本時間にする =="
sudo timedatectl set-timezone Asia/Tokyo

echo "== 2/5 スワップ（メモリ不足の保険）を1GB作る =="
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 1G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

echo "== 3/5 Python とライブラリを入れる =="
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip libgomp1
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install pandas numpy scikit-learn lightgbm requests beautifulsoup4 lxml gspread google-auth

echo "== 4/5 動作確認（1回だけBotを動かす） =="
PYTHONIOENCODING=utf-8 .venv/bin/python auto_bot.py || { echo "Botの起動でエラーが出ました。表示を確認してください。"; exit 1; }

echo "== 5/5 1分おきに自動で動かす設定（cron） =="
# 朝7時〜夜22時台まで毎分。古い設定があれば置き換える
( crontab -l 2>/dev/null | grep -v "kyotei_ai" ; \
  echo "* 7-22 * * * cd $APP_DIR && PYTHONIOENCODING=utf-8 .venv/bin/python auto_bot.py >/dev/null 2>&1" ) | crontab -
crontab -l

echo ""
echo "セットアップ完了！ 動作記録は $APP_DIR/bot_logs/ に出ます。"
echo "※ PCのタスクスケジューラのBotは、二重記録を防ぐために無効にしてください。"
