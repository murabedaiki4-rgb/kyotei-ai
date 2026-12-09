#!/bin/bash
# ボートレース公式サイト・番組表ファイルに、このサーバーからつながるか確認する
echo "== ボートレース公式サイト =="
curl -s -o /dev/null -w "結果: %{http_code}（200ならOK）\n" -A "Mozilla/5.0" "https://www.boatrace.jp/owpc/pc/race/index"
echo "== 番組表ファイル（mbrace） =="
YM=$(TZ=Asia/Tokyo date -d "yesterday" +%Y%m); YMD=$(TZ=Asia/Tokyo date -d "yesterday" +%y%m%d)
curl -s -o /dev/null -w "結果: %{http_code}（200ならOK）\n" -A "Mozilla/5.0" "https://www1.mbrace.or.jp/od2/B/${YM}/b${YMD}.lzh"
