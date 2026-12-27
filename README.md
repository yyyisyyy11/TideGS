# TideGS v2

[Project](https://sponge-lab.github.io/TideGS) · [Paper](https://arxiv.org/abs/2605.20150)

TideGS trains large 3D Gaussian Splatting scenes by keeping parameters on SSD,
caching blocks in RAM and updating the resident working set on NVIDIA GPUs.
This branch includes Gaussian sharding, asynchronous planning, GPU-resident
Adam and incremental checkpoints.

## Install

Use Linux with a matching CUDA toolkit, PyTorch and C++ compiler. The reference
environment uses Python 3.10, CUDA 12.4, PyTorch 2.4 and torchvision 0.19.
Install PyTorch first. The requirements install the patched gsplat sources
included in this repository.

```bash
python -m pip install setuptools wheel packaging ninja
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install --no-build-isolation ./submodules/clm_kernels ./submodules/simple-knn
```

## Train

Set `SCENE` to the MatrixCity scene directory, `PLY` to its dense point cloud,
`MANIFEST` to the matching prebuilt streaming manifest and `RUN_ROOT` to a
writable directory with space for the SSD cache. The following command writes
a launch script for inspection. Remove `--dry-run` to start training.

```bash
bash scripts/train_matrixcity_1b.sh --dry-run \
  --src "$SCENE" --ply "$PLY" --manifest "$MANIFEST" --root "$RUN_ROOT" \
  --gpus 0,1,2,3,4,5,6,7 --camera-assignment equal --camera-microbatch 2 \
  --bsz 32 --capacity 16384 --max-ram-gb 16 --optimizer-state-mode resident_ssd_cache \
  --debug-max-train-cameras -1 --iterations 32000
```

The batch size and resident block capacity are global. The RAM cache budget
is per rank. At batch size 32, 32,000 camera iterations give 1,000 updates.
Run `bash scripts/train_matrixcity_1b.sh --help` for checkpoint and resume options.
Use a complete checkpoint to resume training. The working cache is mutable.

### Distributed rendering

Heavy-first scheduling is enabled by default for Gaussian-sharded training.
It orders tiles within each camera by decreasing intersection count. Ties
retain tile ID order and the depth order inside each tile is unchanged.
Rebuild the bundled gsplat extension after upgrading an existing checkout.

```bash
(cd submodules/gsplat && python setup.py build_ext --inplace --force)
```

| MatrixCity script | Python training argument | Default | Other values |
| --- | --- | --- | --- |
| `--tile-schedule` | `--tide_tile_schedule` | `heavy_first` | `off` for the original grid order and older extensions |
| `--cuda-graph` | `--tide_cuda_graph` | `off` | `render_loss_backward` |
| `--pair-overflow-policy` | `--tide_pair_overflow_policy` | `eager_split` | `error` |
| `--pair-capacity` | `--tide_pair_capacity` | `0` (int32 limit) | A positive projection pair limit |

All ranks use the same camera microbatch when splitting. If a single
camera per rank exceeds the configured limit, training uses dynamically
allocated eager buffers. Exceeding the int32 limit even then stops the batch.
The global batch, Gaussian count and number of Adam updates stay unchanged.

The optional CUDA graph covers rank-local RGB rendering, L1/SSIM loss and
backward to the projected attributes. Projection, depth sorting, communication,
Gaussian backward, Adam and cache transitions stay outside the graph.
New layouts warm up before capture. The per-rank `[CUDA GRAPH]` log separates
first captures from replays. Summary, light timeline and detailed metric modes
use eager execution, as do gradient sampling and overflow batches.
With metrics enabled, tile percentiles and max-to-mean load imbalance are
reported per rank. The global summary takes the maximum across ranks for
these values.

Run the two-GPU numerical checks from the repository root after installation.

```bash
PYTHONPATH="$PWD/submodules/gsplat:$PWD/submodules/clm_kernels:$PWD/submodules/simple-knn:$PWD:${PYTHONPATH:-}" \
TIDE_SMOKE_GRAPH=1 torchrun --standalone --nproc_per_node=2 tools/run_distributed_pair_smoke.py
```

## Evaluate and test

Both evaluators read one test image ahead and collect per-view metrics in
one GPU-to-host transfer per metric batch. The native evaluator also hints
the next view's missing Gaussian blocks to each worker's CPU cache. These
options leave checkpoint contents and camera selection unchanged.

| Option | Native evaluator | Single-GPU checkpoint evaluator | Default |
| --- | --- | --- | --- |
| Turn off read-ahead | `--disable_prefetch` | `--disable-prefetch` | Read-ahead on |
| Views per SSIM and LPIPS call | `--metric_batch_size` | `--metric-batch-size` | 1 |
| Reuse the packed visibility projection for rendering | `--reuse_projection` | `--reuse-projection` | Off |

For a full native evaluation on an evaluation-ready checkpoint, set
`CHECKPOINT`, `ARGS_JSON` and a fresh `OUTPUT` directory. This example uses
two GPUs and requires the offline AlexNet weights.

```bash
python tools/evaluate_pure_ssd_native.py --checkpoint "$CHECKPOINT" \
  --args_json "$ARGS_JSON" --output_dir "$OUTPUT" --max_test_cameras -1 \
  --eval_workers 2 --lpips required --metric_batch_size 2 --reuse_projection
```

Larger metric batches and projection reuse use more GPU memory. The
checkpoint evaluator limits metric batches to the current render batch.
Compare the same cameras with the defaults before using the optional paths
for reporting, since GPU reductions can round differently. Keep metric
batch size and projection settings unchanged when resuming a native run.
Compare end-to-end times because projection reuse moves work outside the
per-camera render timer.

```bash
python tools/eval_pure_ssd_checkpoint.py --help
python tools/export_pure_ssd_checkpoint_to_ply.py --help
python -m pip install pytest
python -m pytest -q tests
```

Some tests require CUDA or multiple GPUs. The CPU suite exercises cache
consistency, scheduling, serialization and distributed control paths.

## License and citation

TideGS is released under [Apache 2.0](LICENSE). This work builds on
[CLM-GS](https://github.com/nyu-systems/CLM-GS) and
[gsplat](https://github.com/nerfstudio-project/gsplat). Vendored dependencies
retain their own licenses.

```bibtex
@inproceedings{zhong2026tidegs,
  title={{TideGS}: Scalable Training of Over One Billion 3D Gaussian Splatting Primitives via Out-of-Core Optimization},
  author={Zhong, Chonghao and Shi, Linfeng and Chen, Hua and Sun, Tiecheng and Zhao, Hao and Yuan, Binhang and Li, Chaojian},
  booktitle={International Conference on Machine Learning},
  year={2026},
  organization={PMLR}
}
```
