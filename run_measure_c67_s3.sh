#!/bin/bash
# Коллажи v3 (osf.io/pxaz4), зерно 3: меры e_measure_full_c67.py (md5 cf5aa24c…, без изменений) на c6_s3 и c7_s3,
# затем правило H3′ по всем 4 зёрнам (h3p_rules.py: считает правило регистрации, не меняет его).
# Контрольные точки сессии 3 (md5 сверить с выводом ячейки Kaggle до запуска) — ~/binding-vit-data/kaggle_c67_s3/e_full.
# Запуск из папки binding-vit:  caffeinate -i bash run_measure_c67_s3.sh
cd "$(dirname "$0")"
M=$(md5 -q e_measure_full_c67.py 2>/dev/null || md5sum e_measure_full_c67.py | cut -d' ' -f1)
echo "md5 e_measure_full_c67.py: $M  (ожидается cf5aa24cf2b3e75f4690fd1b6516e0a4)"
[ "$M" = "cf5aa24cf2b3e75f4690fd1b6516e0a4" ] || { echo "СТОП: e_measure_full_c67.py изменён"; exit 1; }
CK=~/binding-vit-data/kaggle_c67_s3/e_full
[ -d "$CK/c6_s3" ] && [ -d "$CK/c7_s3" ] || { echo "СТОП: нет $CK/c6_s3 или c7_s3"; exit 1; }
for c in 6 7; do
  if [ -f "e_measure_full_c67_c${c}_s3.csv" ]; then echo "== c${c}_s3: уже есть, пропуск"; continue; fi
  echo "== c${c}_s3  старт $(date '+%H:%M:%S')"
  python -u e_measure_full_c67.py --cond $c --seed 3 --ckpts "$CK" 2>&1 | tee "e_measure_full_c67_c${c}_s3_log.txt"
  echo "== c${c}_s3  конец $(date '+%H:%M:%S'), код ${PIPESTATUS[0]}"
done
python3 h3p_rules.py 2>&1 | tee h3p_rules_log.txt
echo "ВСЁ ГОТОВО $(date '+%H:%M:%S')"
