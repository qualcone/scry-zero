"""Atomic checkpoints: keep the newest N plus best.pt; auto-detect the latest on start."""
from __future__ import annotations

import glob
import os
import random
import time

import numpy as np
import torch


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    # verify before replacing: a damaged save must never overwrite a good one
    import zipfile
    with zipfile.ZipFile(tmp) as z:
        bad = z.testzip()
    if bad is not None:
        raise IOError(f"checkpoint verification failed ({bad}); kept the previous file, bad copy at {tmp}")
    os.replace(tmp, path)


def rng_state():
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


class CheckpointManager:
    def __init__(self, directory, keep=5, keep_backups=None):
        self.dir = directory
        self.keep = keep
        self.keep_backups = int(keep_backups) if keep_backups else None   # None/0 = backups never pruned
        os.makedirs(directory, exist_ok=True)

    def list(self):
        return sorted(glob.glob(os.path.join(self.dir, "ckpt_*.pt")))

    def latest(self):
        files = self.list()
        return files[-1] if files else None

    def save(self, state, step):
        path = os.path.join(self.dir, f"ckpt_{step:012d}.pt")
        _atomic_save(state, path)
        for old in self.list()[:-self.keep]:
            try:
                os.remove(old)
            except OSError:
                pass
        return path

    def save_best(self, state):
        path = os.path.join(self.dir, "best.pt")
        _atomic_save(state, path)
        return path

    def has_backup_step(self, step):
        bdir = os.path.join(self.dir, "backups")
        return bool(glob.glob(os.path.join(bdir, f"*_step{step:012d}.pt")))

    def save_backup(self, state, step, update=None):
        """Snapshot under backups/ — not pruned by keep_checkpoints; with keep_backups=N the oldest beyond N go."""
        bdir = os.path.join(self.dir, "backups")
        os.makedirs(bdir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M")
        tag = f"u{update:06d}_" if update is not None else ""
        path = os.path.join(bdir, f"backup_{ts}_{tag}step{step:012d}.pt")
        _atomic_save(state, path)
        if self.keep_backups:
            # backup_YYYYmmdd_HHMM_u..._step....pt: sort by the step number (timestamps reset across machines)
            # over the limit: thin evenly instead of dropping the oldest - repeatedly delete the backup whose
            # neighbours are closest together (first and newest always kept), so the survivors stay evenly spread
            # over the whole run (like deleting every other one, without wiping out the already sparse old part)
            files = sorted(glob.glob(os.path.join(bdir, "backup_*_step*.pt")), key=lambda f: (int(f.rsplit("_step", 1)[1][:-3]), f))
            steps = [int(f.rsplit("_step", 1)[1][:-3]) for f in files]
            while len(files) > max(2, self.keep_backups):
                i = min(range(1, len(files) - 1), key=lambda j: (steps[j + 1] - steps[j - 1], j))
                try:
                    os.remove(files[i])
                except OSError:
                    pass
                del files[i], steps[i]
        return path

    @staticmethod
    def load(path, device="cpu"):
        return torch.load(path, map_location=device, weights_only=False)
