#!/bin/bash
# Этап 3h: обучаемая связь перед сеткой — spread N=3 и N=4, comm=learned, сид 0, 12 млн, IPPO и MAPPO, GPU.
# Конфигурация без изменений (configs/): нормировка награды, lr 5e-4, entropy 0.01, max_steps 100,
# минибатчи 9x2000, 60 сред x 100 шагов, оценка 100 эпизодов каждые 60 тыс. кадров.
cd "$(dirname "$0")/../.."  # корень репозитория
D=results/stage3h
run() {  # n algo
  .venv/Scripts/python.exe -m marl.train --task spread --algo $2 --n $1 --comm learned --seed 0 \
    --frames 12000000 --runs-dir $D/runs --force > $D/spread_n$1_$2.out 2> $D/spread_n$1_$2.err &
}
for a in ippo mappo; do run 3 $a; run 4 $a; done
wait
echo ALL DONE
