"""Bounded camera I/O and per-view metrics shared by the SSD evaluators."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import islice


@contextmanager
def prefetch_one(items, load, *, enabled=True):
    """Start one CPU read ahead, deliver in order, and join before teardown."""
    if not enabled:
        yield map(load, items)
        return

    items = iter(items)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="eval-camera") as pool:
        def submit():
            try:
                item = next(items)
            except StopIteration:
                return None
            return pool.submit(load, item)

        def results(pending):
            while pending is not None:
                value = pending.result()
                pending = submit()
                yield value

        yield results(submit())


def score_views(views, batch_size, ssim, lpips):
    """Consume (metadata, RGB, GT) in order, with one host read per metric batch.

    Each view owns its rendered image and GT, never a mutable Gaussian slot.
    Keep the original scalar reductions for the default single-view path.
    """
    import torch

    if batch_size < 1:
        raise ValueError("metric batch size must be positive")
    views = iter(views)
    while group := list(islice(views, batch_size)):
        for _, render, target in group:
            if render.shape != target.shape:
                raise ValueError(f"render and GT shapes differ: {render.shape} vs {target.shape}")
        if len(group) == 1:
            _, render, target = group[0]
            images, targets = render.unsqueeze(0), target.unsqueeze(0)
            mse = (render - target).square().mean().reshape(1)
            similarity = ssim(images, targets).reshape(1)
        else:
            images = torch.stack([view[1] for view in group])
            targets = torch.stack([view[2] for view in group])
            mse = (images - targets).square().mean(dim=(1, 2, 3))
            similarity = ssim(images, targets, size_average=False)
        columns = [mse, similarity]
        if lpips is not None:
            columns.append(lpips(images, targets).reshape(len(group)))
        scores = torch.stack(columns, dim=1).tolist()
        del images, targets, columns
        for (metadata, render, target), values in zip(group, scores):
            yield metadata, render, target, values[0], values[1], values[2] if lpips is not None else None
        del group, render, target
