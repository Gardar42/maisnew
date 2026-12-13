#!/bin/bash
# Этап 3i: часовой прогон перед сеткой — spread N=5 (30 млн) и speaker_listener (20 млн), сид 0, IPPO и MAPPO, GPU.
# Конфигурация обучения без изменений (configs/): нормировка награды, lr 5e-4, entropy 0.01, max_steps 100,
# минибатчи 9x2000, 60 сред x 100 шагов. Меняется только интервал оценки при обучении: 2.004 млн кадров
# (334 итерации по 6000; кратно размеру батча), 100 эпизодов. Бюджет округляется вверх: 30.06 и 20.04 млн.
cd "$(dirname "$0")/../.."  # корень репозитория
D=results/stage3i
EI=evaluation_interval=2004000
.venv/Scripts/python.exe -m marl.train --task spread --algo ippo --n 5 --seed 0 --frames 30000000 \
  --runs-dir $D/runs --force --set $EI > $D/spread_n5_ippo.out 2> $D/spread_n5_ippo.err &
.venv/Scripts/python.exe -m marl.train --task spread --algo mappo --n 5 --seed 0 --frames 30000000 \
  --runs-dir $D/runs --force --set $EI > $D/spread_n5_mappo.out 2> $D/spread_n5_mappo.err &
.venv/Scripts/python.exe -m marl.train --task speaker_listener --algo ippo --seed 0 --frames 20000000 \
  --runs-dir $D/runs --force --set $EI > $D/sl_ippo.out 2> $D/sl_ippo.err &
.venv/Scripts/python.exe -m marl.train --task speaker_listener --algo mappo --seed 0 --frames 20000000 \
  --runs-dir $D/runs --force --set $EI > $D/sl_mappo.out 2> $D/sl_mappo.err &
wait
echo ALL DONE
