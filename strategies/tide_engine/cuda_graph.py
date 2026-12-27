"""Capture only the fixed-shape, rank-local packed RGB pixel/loss/VJP stage.

The packed projection, tile sorting, communication and Gaussian backward are
outside the graph. No graph holds references to a resident working set.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import warnings

import torch

from .pair_capacity import INT32_PAIR_LIMIT


_PIXEL_FIELDS = ("means2d", "conics", "colors", "opacities")


@dataclass(frozen=True)
class _Layout:
    active_rows: int
    cameras: int
    height: int
    width: int
    tile_size: int
    device: object
    stream: int
    dtype: object
    target_dtype: object
    sh_degree: int
    background: bool
    schedule: str
    pair_limit: int

    def compatible(self, other):
        # Owner rows change with the upstream visibility filter. They are
        # not an input to the post-exchange kernel. A different owner layout
        # may alias this graph *only* after both packed sizes have been checked.
        return self == other or replace(self, active_rows=other.active_rows) == other


@dataclass(frozen=True)
class _Key:
    layout: _Layout
    pair_capacity: int
    intersection_capacity: int

    def fits(self, rows, intersections):
        return rows <= self.pair_capacity and intersections <= self.intersection_capacity


def _capacity(count, limit):
    """Grow in powers of two without reserving the full scene's upper bound."""
    if not 0 < count <= limit:
        raise ValueError(f"Invalid graph input count {count} for capacity {limit}")
    return min(1 << (count - 1).bit_length(), limit)


class _Entry:
    def __init__(self, key, values, offsets, ids, targets, background):
        self.values = tuple(
            value.new_empty((key.pair_capacity, *value.shape[1:]), requires_grad=True)
            for value in values
        )
        self.offsets = torch.empty_like(offsets, memory_format=torch.contiguous_format)
        self.ids = ids.new_empty((key.intersection_capacity,))
        self.targets = targets[0].new_empty((len(targets), *targets[0].shape))
        self.background = None if background is None else torch.empty_like(background)
        self.graph = self.outputs = None

    def stage(self, values, offsets, ids, targets, background):
        # A right-aligned ID list makes the implicit end of the last tile
        # exactly equal to the static buffer length. Every shifted interval
        # still references only real, depth-sorted IDs. No fake Gaussians.
        prefix = self.ids.numel() - ids.numel()
        with torch.no_grad():
            for static, current in zip(self.values, values):
                static[:len(current)].copy_(current)
            self.ids[prefix:].copy_(ids)
            torch.add(offsets, prefix, out=self.offsets)
            torch.stack(targets, out=self.targets)
            if background is not None:
                self.background.copy_(background)

    def compute(self, layout, rasterize, loss_fn):
        images, alpha = rasterize(
            *self.values, layout.width, layout.height, layout.tile_size, self.offsets,
            self.ids, backgrounds=self.background, packed=True, absgrad=False,
        )
        losses = torch.stack([
            loss_fn(image.permute(2, 0, 1).contiguous(), target)
            for image, target in zip(images, self.targets)
        ])
        # Compute a fresh VJP, never accumulate into graph-owned .grad buffers.
        grads = torch.autograd.grad(losses.sum(), self.values)
        return images.detach(), alpha.detach(), losses.detach(), tuple(g.detach() for g in grads)


class FixedShapeCudaGraphCache:
    """Bounded local cache. Warm once, capture once, then replay on the caller stream."""

    def __init__(self, enabled=False, max_entries=2):
        self.enabled = bool(enabled)
        self.max_entries = max(1, int(max_entries))
        self._entries = OrderedDict()
        self._disabled = set()
        self._stream = None
        self.capture_count = self.replay_count = self.eager_count = 0
        self.capture_failures = self.capacity_misses = self.warmup_count = 0
        self.last_error = None

    @property
    def hit_count(self):
        return self.replay_count

    @property
    def miss_count(self):
        return self.capture_count + self.eager_count

    def clear(self):
        self._entries.clear()
        self._disabled.clear()
        self._stream = None

    def _select(self, layout, rows, intersections):
        # The cache is intentionally tiny. Keep a high-water mark for each
        # compatible pixel layout to avoid recapturing for every camera.
        for key in reversed(self._entries):
            if not key.layout.compatible(layout):
                continue
            if key.fits(rows, intersections):
                entry = self._entries.pop(key)
                key = replace(key, layout=layout)
                self._entries[key] = entry
                return key, entry
            self.capacity_misses += 1
            rows = max(rows, key.pair_capacity)
            intersections = max(intersections, key.intersection_capacity)
            del self._entries[key]
            break
        key = _Key(layout, _capacity(rows, layout.pair_limit),
                   _capacity(intersections, INT32_PAIR_LIMIT))
        return key, None

    def _execute(self, layout, values, offsets, ids, targets, background, rasterize, loss_fn):
        rows = len(values[0])
        signature = replace(layout, active_rows=0)
        if (not self.enabled or signature in self._disabled or not 0 < rows <= layout.pair_limit
                or not 0 < ids.numel() <= INT32_PAIR_LIMIT):
            self.eager_count += 1
            return None
        key, entry = self._select(layout, rows, ids.numel())
        current = torch.cuda.current_stream(layout.device)
        try:
            if entry is None:
                while len(self._entries) >= self.max_entries:
                    self._entries.popitem(last=False)
                entry = _Entry(key, values, offsets, ids, targets, background)
                self._entries[key] = entry
                if self._stream is None or self._stream.device != layout.device:
                    self._stream = torch.cuda.Stream(device=layout.device)
                entry.stage(values, offsets, ids, targets, background)
                self._stream.wait_stream(current)
                try:
                    with torch.cuda.stream(self._stream):
                        result = entry.compute(layout, rasterize, loss_fn)
                finally:
                    current.wait_stream(self._stream)
                for tensor in (*result[:3], *result[3]):
                    tensor.record_stream(current)
                self.warmup_count += 1
                self.eager_count += 1
                return result
            entry.stage(values, offsets, ids, targets, background)
            if entry.graph is None:
                # Do not use torch.cuda.graph's global synchronize/empty_cache.
                # C1/C2 may be running on a different thread and stream.
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.stream(self._stream):
                    graph.capture_begin(capture_error_mode="thread_local")
                    try:
                        outputs = entry.compute(layout, rasterize, loss_fn)
                    except BaseException as original:
                        # A failed capture must end before eager fallback. Keep
                        # the original operator's error if capture_end also fails.
                        try:
                            graph.capture_end()
                        except RuntimeError as end_error:
                            raise original from end_error
                        raise
                    else:
                        graph.capture_end()
                entry.graph, entry.outputs = graph, outputs
                mode = "capture"
            else:
                mode = "replay"
        except Exception as exc:
            # No collective or update has run inside this boundary. Discard
            # the local graph and use the unchanged eager autograd path.
            self._entries.pop(key, None)
            self._disabled.add(signature)
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.capture_failures += 1
            self.eager_count += 1
            warnings.warn(f"TideGS pixel graph disabled for this layout: {self.last_error}")
            return None

        # Recording does not execute the step. Launch once even on capture.
        # Replay errors propagate: rerunning a partially launched graph is unsafe.
        entry.graph.replay()
        if mode == "capture":
            self.capture_count += 1
        else:
            self.replay_count += 1
        return entry.outputs


class PixelGraphStep:
    """One microbatch's interface between gsplat, the local graph and upstream autograd."""

    def __init__(self, cache, *, active_rows, sh_degree, pair_limit, targets, loss_fn):
        self.cache = cache
        self.active_rows = int(active_rows)
        self.sh_degree = int(sh_degree)
        self.pair_limit = int(pair_limit)
        self.targets = tuple(targets)
        self.loss_fn = loss_fn
        self.losses = self.gradients = self.inputs = None

    def __call__(self, means2d, conics, colors, opacities, width, height, tile_size,
                 isect_offsets, flatten_ids, *, backgrounds, packed, absgrad):
        from gsplat.cuda._wrapper import rasterize_to_pixels

        values = (means2d, conics, colors, opacities)
        device = means2d.device
        result = None
        if (packed and not absgrad and means2d.is_cuda and colors.shape[-1] == 3
                and all(v.device == device and v.dtype == torch.float32 for v in values)
                and len(self.targets) == isect_offsets.shape[0]
                and all(t.device == device and t.dtype == self.targets[0].dtype
                        and tuple(t.shape) == (3, height, width) for t in self.targets)
                and (backgrounds is None or not backgrounds.requires_grad)):
            layout = _Layout(
                self.active_rows, len(self.targets), height, width, tile_size, device,
                torch.cuda.current_stream(device).cuda_stream, means2d.dtype,
                self.targets[0].dtype, self.sh_degree, backgrounds is not None,
                getattr(torch, "_tide_tile_schedule", "off"), self.pair_limit,
            )
            result = self.cache._execute(
                layout, values, isect_offsets, flatten_ids, self.targets,
                backgrounds, rasterize_to_pixels, self.loss_fn,
            )
        else:
            self.cache.eager_count += 1
        if result is None:
            return rasterize_to_pixels(
                *values, width, height, tile_size, isect_offsets, flatten_ids,
                backgrounds=backgrounds, packed=packed, absgrad=absgrad,
            )
        images, alpha, losses, gradients = result
        # C2 on the communication stream and the batch loss list can outlive
        # the next replay. Give them independent, unpadded storage.
        self.losses = losses.clone().unbind()
        self.inputs = values
        self.gradients = {name: grad[:len(means2d)].clone()
                          for name, grad in zip(_PIXEL_FIELDS, gradients)}
        return images, alpha

    def backward(self):
        pairs = [(value, self.gradients[name]) for name, value in zip(_PIXEL_FIELDS, self.inputs)
                 if value.requires_grad]
        torch.autograd.backward([v for v, _ in pairs], [g for _, g in pairs])
