#!/bin/bash
# Этап 3e: последняя проверка MAPPO в spread N=3 (сид 0, 12 млн, lr 5e-4, entropy 0.01, GPU).
cd "$(dirname "$0")/../.."  # корень репозитория
D=results/stage3e
for v in builtin_mappo rnorm_mappo rnorm_ippo; do
  .venv/Scripts/python.exe $D/run.py $v > $D/$v.out 2> $D/$v.err &
done
wait
echo ALL DONE
