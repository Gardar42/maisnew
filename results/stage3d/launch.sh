#!/bin/bash
# Этап 3d: spread N=3 сиды 1, 2 (IPPO, MAPPO, MAPPO-AS) + MAPPO-AS сид 0, 30 млн;
# speaker_listener IPPO/MAPPO сид 0, 20 млн. entropy_coef=0.01, lr=5e-4 (из configs/).
cd "$(dirname "$0")/../.."  # корень репозитория
PY=.venv/Scripts/python.exe
D=results/stage3d
run_spread() {  # algo seed
  $PY -m marl.train --task spread --algo $1 --n 3 --comm none --seed $2 --frames 30000000 \
    --runs-dir $D --set checkpoint_interval=1980000 keep_checkpoints_num=20 \
    > $D/spread_$1_s$2.out 2> $D/spread_$1_s$2.err &
}
for s in 1 2; do for a in ippo mappo mappo_as; do run_spread $a $s; done; done
run_spread mappo_as 0
for a in ippo mappo; do
  $PY -m marl.train --task speaker_listener --algo $a --seed 0 --frames 20000000 \
    --runs-dir $D > $D/sl_$a.out 2> $D/sl_$a.err &
done
wait
echo ALL DONE
