"""CPU-side partitioning, result commits and worker lifecycle for evaluation."""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path
import subprocess
import time

from tools import eval_protocol as proto


def camera_windows(total: int, workers: int):
    if total < 1 or workers < 1:
        raise ValueError("evaluation needs at least one camera and one worker")
    workers = min(total, workers)
    size, extra = divmod(total, workers)
    start = 0
    windows = []
    for rank in range(workers):
        stop = start + size + (rank < extra)
        windows.append((start, stop))
        start = stop
    return windows


def validate_diagnostic_indices(indices, total):
    indices = [int(value) for value in indices]
    if len(set(indices)) != len(indices) or any(value < 0 or value >= total for value in indices):
        raise ValueError("diagnostic indices must be unique camera indices in the selected protocol")
    return indices


def read_camera_rows(path: Path, cameras, *, complete=False, lpips_required=False):
    """Validate camera identity, including partial CSV tails after interruption."""
    expected = {int(camera["eval_index"]): camera for camera in cameras}
    rows = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                try:
                    index = int(row["eval_index"])
                    mse, psnr, ssim = (float(row[key]) for key in ("mse", "psnr", "ssim"))
                    valid = (math.isfinite(mse) and mse >= 0 and math.isfinite(ssim)
                             and (math.isfinite(psnr) or (mse == 0 and psnr == math.inf))
                             and int(row["visible_blocks"]) >= 0 and None not in row)
                    if lpips_required or row.get("lpips"):
                        valid = valid and math.isfinite(float(row.get("lpips", "")))
                except (KeyError, TypeError, ValueError):
                    valid = False
                if not valid:
                    if complete:
                        raise ValueError(f"invalid evaluation row in {path}")
                    continue
                camera = expected.get(index)
                if (camera is None or row.get("image_id") != camera["image_id"]
                        or row.get("image_name") != camera["image_name"]
                        or row.get("dataset_frame_index") != str(camera["dataset_frame_index"])):
                    raise ValueError(f"evaluation camera identity differs at index {index} in {path}")
                if index in rows and complete:
                    raise ValueError(f"duplicate evaluation index {index} in {path}")
                rows[index] = row
    if complete and set(rows) != set(expected):
        raise ValueError(f"evaluation coverage differs in {path}: {len(rows)} / {len(expected)}")
    return rows


class BatchedResultWriter:
    """Commit complete CSV rows together, repairing a partial tail on resume."""
    def __init__(self, path: Path, *, flush_every=32, initial_rows=None):
        if flush_every < 1:
            raise ValueError("flush_every must be positive")
        self.path = Path(path)
        self.flush_every = flush_every
        self.pending = []
        self.committed = len(initial_rows or {})
        if initial_rows is not None:
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            with temporary.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=proto.PER_CAMERA_FIELDS)
                writer.writeheader()
                writer.writerows(initial_rows[index] for index in sorted(initial_rows))
                stream.flush()
            os.replace(temporary, self.path)
        self.stream = self.path.open("a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.stream, fieldnames=proto.PER_CAMERA_FIELDS)
        if self.path.stat().st_size == 0:
            self.writer.writeheader()
            self.stream.flush()

    def add(self, row):
        self.pending.append(row)
        if len(self.pending) >= self.flush_every:
            return self.flush()
        return False

    def flush(self):
        if not self.pending:
            return False
        self.writer.writerows(self.pending)
        self.stream.flush()
        self.committed += len(self.pending)
        self.pending.clear()
        return True

    def close(self):
        if self.stream.closed:
            return
        try:
            self.flush()
        finally:
            self.stream.close()


def launch_workers(commands, log_paths, *, resume=False, progress=None):
    """Stop the remaining workers promptly when one exits unsuccessfully."""
    if not commands or len(commands) != len(log_paths):
        raise ValueError("each evaluation worker needs a command and a log path")
    processes, streams = [], []
    next_progress = 0.0
    try:
        for command, path in zip(commands, log_paths):
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = path.open("ab" if resume else "xb")
            streams.append(stream)
            processes.append(subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT))
        while True:
            codes = [process.poll() for process in processes]
            for rank, code in enumerate(codes):
                if code not in (None, 0):
                    raise RuntimeError(f"evaluation worker {rank} failed with exit code {code}; see {log_paths[rank]}")
            if all(code == 0 for code in codes):
                return
            if progress and time.monotonic() >= next_progress:
                progress()
                next_progress = time.monotonic() + 5.0
            time.sleep(0.1)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for stream in streams:
            stream.close()
