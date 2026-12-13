#!/bin/bash
# Шаг 2 перед сеткой: spread N=3 (сиды 1, 2; 12 млн) и N=7 (сид 0; 20 млн), IPPO и MAPPO, GPU.
# Нормировка награды, lr 5e-4, entropy 0.01, max_steps 100 — общий набор из configs/.
cd "$(dirname "$0")/../.."  # корень репозитория
D=results/stage3f
run() {  # n seed algo frames
  .venv/Scripts/python.exe -m marl.train --task spread --algo $3 --n $1 --seed $2 \
    --frames $4 --runs-dir $D/runs --force > $D/n$1_s$2_$3.out 2> $D/n$1_s$2_$3.err &
}
for s in 1 2; do for a in ippo mappo; do run 3 $s $a 12000000; done; done
for a in ippo mappo; do run 7 0 $a 20000000; done
wait
echo ALL DONE
