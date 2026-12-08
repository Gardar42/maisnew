"""Продолжение остановленного прогона stage3d с чекпоинта (dev_notes, разд. 14)."""

import sys

import torch
from benchmarl.experiment import Experiment

if __name__ == "__main__":
    torch.set_num_threads(1)
    Experiment.reload_from_file(sys.argv[1]).run()
