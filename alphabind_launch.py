"""Run alphabind.models.train_model unchanged except that Lightning's CSVLogger flushes metrics.csv every step.

The trainer logs with CSVLogger, which writes metrics.csv every 100 steps by default; a small dataset would show nothing
until the end of training. Flushing every logged step lets the live curves follow the run. Training is unchanged.
Usage: python alphabind_launch.py --dataset_csv_path ... (the same options as `python -m alphabind.models.train_model`)
"""

import runpy

from lightning.pytorch.loggers import CSVLogger

_original_init = CSVLogger.__init__


def _init(self, *args, **kwargs):
    kwargs.setdefault("flush_logs_every_n_steps", 1)
    _original_init(self, *args, **kwargs)


CSVLogger.__init__ = _init

if __name__ == "__main__":
    runpy.run_module("alphabind.models.train_model", run_name="__main__", alter_sys=True)
