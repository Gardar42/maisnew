#!/bin/bash
# Продолжение этапа 3d после остановки 2026-12-07 ~21:10: spread — с чекпоинта 13.86 млн до 30 млн;
# speaker_listener — заново (старые папки переименованы в *_stopped), 20 млн, с чекпоинтами.
cd "$(dirname "$0")/../.."  # корень репозитория
PY=.venv/Scripts/python.exe
D=results/stage3d
for run in spread_ippo_n3_none_s1 spread_ippo_n3_none_s2 spread_mappo_n3_none_s1 \
           spread_mappo_n3_none_s2 spread_mappo_as_n3_none_s0 spread_mappo_as_n3_none_s1 \
           spread_mappo_as_n3_none_s2; do
  ckpt=$(ls $D/$run/*/checkpoints/checkpoint_13860000.pt)
  $PY $D/resume.py "$ckpt" > $D/${run}_resume.out 2> $D/${run}_resume.err &
done
for a in ippo mappo; do
  $PY -m marl.train --task speaker_listener --algo $a --seed 0 --frames 20000000 \
    --runs-dir $D --set checkpoint_interval=1980000 keep_checkpoints_num=20 \
    > $D/sl_$a.out 2> $D/sl_$a.err &
done
wait
echo ALL DONE
