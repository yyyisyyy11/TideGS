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

## Evaluate and test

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
