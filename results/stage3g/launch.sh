#!/bin/bash
# Проверка масштаба перед сеткой: spread N=4, N=5 (15 млн) и tag N=3 (20 млн), сид 0, IPPO и MAPPO, GPU.
# Конфигурация без изменений (configs/): нормировка награды, lr 5e-4, entropy 0.01, max_steps 100,
# минибатчи 9x2000, 60 сред x 100 шагов, оценка 100 эпизодов каждые 60 тыс. кадров.
cd "$(dirname "$0")/../.."  # корень репозитория
D=results/stage3g
run() {  # task n algo frames
  .venv/Scripts/python.exe -m marl.train --task $1 --algo $3 --n $2 --seed 0 \
    --frames $4 --runs-dir $D/runs --force > $D/$1_n$2_$3.out 2> $D/$1_n$2_$3.err &
}
for a in ippo mappo; do run spread 4 $a 15000000; run spread 5 $a 15000000; run tag 3 $a 20000000; done
wait
echo ALL DONE
