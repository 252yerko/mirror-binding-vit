#!/bin/bash
# Опыт R (условие 8): зарегистрированные меры e_measure_full.py (ducms, md5 a5bd4b27…, без изменений) на 4 обучениях условия 8,
# затем правило R1 (r8_rules.py). Контрольные точки (вывод сессии Kaggle) — ~/binding-vit-data/kaggle_r8/e_full/c8_s<зерно>/,
# логи обучения — ~/binding-vit-data/kaggle_r8/e_full_c8_s<зерно>_log.txt. Запуск из папки binding-vit:
#   caffeinate -i bash run_measure_r8.sh
cd "$(dirname "$0")"
M=$(md5 -q e_measure_full.py 2>/dev/null || md5sum e_measure_full.py | cut -d' ' -f1)
echo "md5 e_measure_full.py: $M  (ожидается a5bd4b271cbf96936846484a54667a6b)"
[ "$M" = "a5bd4b271cbf96936846484a54667a6b" ] || { echo "СТОП: e_measure_full.py изменён"; exit 1; }
CK=~/binding-vit-data/kaggle_r8/e_full
for s in 0 1 2 3; do
  if [ -f "e_measure_full_c8_s${s}.csv" ]; then echo "== c8_s${s}: уже есть, пропуск"; continue; fi
  echo "== c8_s${s}  старт $(date '+%H:%M:%S')"
  python -u e_measure_full.py --cond 8 --seed $s --ckpts "$CK" 2>&1 | tee "e_measure_full_c8_s${s}_log.txt"
  echo "== c8_s${s}  конец $(date '+%H:%M:%S'), код ${PIPESTATUS[0]}"
done
python -u r8_rules.py --logs ~/binding-vit-data/kaggle_r8 2>&1 | tee r8_rules_log.txt
echo "ВСЁ ГОТОВО $(date '+%H:%M:%S')"
