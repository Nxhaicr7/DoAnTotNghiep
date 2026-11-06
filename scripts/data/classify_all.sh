#!/bin/bash
cd /home/nxhai/Downloads/DoAnTotNghiep
PY=~/vton_bench/.venv_cat/bin/python
for r in Asia_shops/musinsa VN_shops/haravan/aristino.com VN_shops/haravan/nemshop.vn VN_shops/haravan/biluxury.vn VN_shops/haravan/torano.vn VN_shops/haravan/marcfashion.vn VN_shops/haravan/chicland.vn VN_shops/haravan/dottie.vn; do
  echo "=== $r"; $PY scripts/data/classify_worn_flat.py $r 2>&1 | grep -v -i "warn"
done
echo CLASSIFY_DONE
