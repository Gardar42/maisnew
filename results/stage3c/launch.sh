#!/bin/bash
# Этап 3c: проба entropy_coef 0.03 / 0.05 (одинаково для IPPO и MAPPO), сид 0.
cd "$(dirname "$0")/../.."  # корень репозитория
PY=.venv/Scripts/python.exe
for ent in 0.03 0.05; do
  D=results/stage3c/ent$ent
  mkdir -p $D
  for algo in ippo mappo; do
    $PY -m marl.train --task speaker_listener --algo $algo --seed 0 --frames 5000000 \
      --runs-dir $D --set algo.entropy_coef=$ent > $D/sl_$algo.out 2> $D/sl_$algo.err &
    $PY -m marl.train --task spread --algo $algo --n 3 --comm none --seed 0 --frames 30000000 \
      --runs-dir $D --set algo.entropy_coef=$ent checkpoint_interval=1980000 keep_checkpoints_num=20 \
      > $D/spread_$algo.out 2> $D/spread_$algo.err &
  done
done
wait
echo ALL DONE
