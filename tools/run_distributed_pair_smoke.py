"""One-step correctness checks with real TideGS rendering, loss, NCCL and Adam.

Run with torchrun --standalone --nproc_per_node=2 and the pinned
extensions on PYTHONPATH. Only the resident block loader is synthetic.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from gsplat.cuda import _wrapper

from strategies.tide_engine import distributed_engine as engine
from strategies.tide_engine.distributed_plan import DistributedBatchPlan
from strategies.tide_engine.gpu_resident_optimizer import GPUResidentAdam
from strategies.tide_engine.gsplat_backend import prepare_distributed_gsplat
from utils import general_utils
from utils.distributed import DistributedContext


HEIGHT, WIDTH, VIEWS, BLOCK = 48, 64, 4, 96
LR, EPS = 1e-3, 1e-8


def make_scene(context):
    rank, world = context.rank, context.world_size
    device = torch.device("cuda", context.local_rank)
    rows = [32, BLOCK]
    plan = DistributedBatchPlan(
        iteration=1, epoch=0, global_camera_ids=list(range(VIEWS * world)),
        rank_camera_ids=[list(range(r * VIEWS, (r + 1) * VIEWS)) for r in range(world)],
        rank_resident_blocks=[[r] for r in range(world)],
        rank_active_blocks=[[r] for r in range(world)],
        global_active_blocks=list(range(world)), global_resident_blocks=list(range(world)),
        rank_owner_active_rows=rows,
    )
    torch.manual_seed(493 + rank)
    n = rows[rank]
    xyz = torch.rand((n, 3), device=device)
    xyz[:, :2] = (xyz[:, :2] - 0.5) * 1.55
    xyz[:, 2] += 2.0
    params = dict(
        xyz=xyz, scaling=(torch.rand((n, 3), device=device) * 0.08 + 0.035).log(),
        rotation=torch.randn((n, 4), device=device),
        opacity=torch.rand((n, 1), device=device) - 0.6,
        features_dc=torch.randn((n, 3), device=device) * 0.1,
        features_rest=torch.randn((n, 45), device=device) * 0.05,
    )
    cameras = []
    for idx in plan.rank_camera_ids[rank]:
        view = torch.eye(4, device=device)
        view[0, 3], view[1, 3] = 0.025 * idx, -0.012 * idx
        cameras.append(SimpleNamespace(
            global_idx=idx, world_view_transform=view.T,
            K=torch.tensor([[53.0 + idx, 0, WIDTH / 2], [0, 54.0, HEIGHT / 2],
                            [0, 0, 1]], device=device),
            original_image=torch.rand((3, HEIGHT, WIDTH), device=device) * 255.0,
        ))
    return plan, params, cameras


def resident_fixture(context, initial, args):
    rank = context.rank
    n, device = len(initial["xyz"]), initial["xyz"].device
    manager = SimpleNamespace(
        device=device, loaded_blocks=[rank], block_to_gpu_slice={rank: slice(0, n)},
        layout_version=1, local_to_global_idx=torch.arange(n, device=device) + rank * BLOCK,
        load_visible_blocks_with_retention=lambda **kw: (
            {key: value.clone() for key, value in initial.items()}, {}
        ),
        stage_block_bounds=lambda blocks: None, prepare_for_retention=lambda: None,
    )
    cache = SimpleNamespace(
        set_foreground_iteration=lambda it: None, get_io_counters=lambda: {},
        get_block_versions=lambda blocks: {}, drain_io_events=lambda: [],
    )
    storage = SimpleNamespace(cache=cache, bind_resident_writeback=lambda state, manager: None)
    model = SimpleNamespace(
        args=args, gpu_working_set_manager=manager, _block_reader=None, active_sh_degree=3,
        scaling_activation=torch.exp, opacity_activation=torch.sigmoid,
        rotation_activation=torch.nn.functional.normalize,
        optimizer=SimpleNamespace(columns_lr=[LR] * 6,
                                  param_groups=[dict(betas=(0.9, 0.999), eps=EPS)]),
    )
    return model, storage


def check(condition, detail):
    if not condition:
        raise AssertionError(detail)


def check_tiles(schedules, expected_size, heavy):
    check(len(schedules) == (VIEWS // expected_size if heavy else 0), "tile call count")
    changed = 0
    for counts, order in schedules:
        check(order.shape == (expected_size, (HEIGHT // 16) * (WIDTH // 16)), order.shape)
        for costs, ids in zip(counts.flatten(1).tolist(), order.tolist()):
            original = list(range(len(costs)))
            check(ids == sorted(original, key=lambda i: -costs[i]), (costs, ids))
            changed += int(ids != original)
    check(not heavy or changed > 0, "heavy_first did not reorder any tiles")
    return changed


def verify_first_step(initial, grad, updated, batch_size):
    # Independently reconstruct the bias-corrected first Adam update in FP64.
    # Compare the stored FP32 parameter, allowing one ULP and the rounding of
    # Triton's FP32 (1-beta2) and bias-correction terms.
    g = grad.double() / batch_size
    expected = initial.double() - LR * g / (g.abs() + EPS)
    ulp = (torch.nextafter(initial.abs(), torch.full_like(initial, float("inf")))
           - initial.abs()).double()
    residual = (updated.double() - expected).abs()
    check((residual <= ulp + LR * 1e-5).all().item(),
          f"first Adam step does not match gradient: max residual {residual.max().item()}")
    return residual.max().item()


def compare(results, reference):
    # Compare both the updated values and the much smaller actual Adam deltas.
    limits = dict(image=(1e-6, 1e-5), loss=(1e-6, 1e-5), grad=(1e-8, 1e-4),
                  param=(1e-7, 1e-4), update=(1e-7, 1e-4))
    errors = {}
    for key, value in results.items():
        kind = key.split("/")[0]
        check(torch.isfinite(value).all().item(), f"nonfinite {key}")
        check(value.abs().max().item() > 0, f"empty {key}")
        if reference is None:
            continue
        target = reference[key]
        atol, rtol = limits[kind]
        diff = (value - target).abs().max().item()
        errors[kind] = max(errors.get(kind, 0.0), diff)
        if kind == "update":
            # A small reduction-order difference in g near eps can be amplified
            # by Adam. Account for this only when both runs predict that change
            # from their independently verified input gradients. Keep a hard
            # bound of 0.1% of the learning rate on any actual delta difference.
            outliers = ~torch.isclose(value, target, atol=atol, rtol=rtol)
            if outliers.any().item():
                gkey = key.replace("update/", "grad/")
                g, ref_g = results[gkey][outliers], reference[gkey][outliers]
                torch.testing.assert_close(g, ref_g, atol=1e-9, rtol=1e-4)
                check(diff <= LR * 1e-3, f"{key}: update discrepancy {diff}")
                errors["sensitive_update_elements"] = (
                    errors.get("sensitive_update_elements", 0) + int(outliers.sum().item())
                )
                continue
        torch.testing.assert_close(value, target, atol=atol, rtol=rtol, msg=lambda m: f"{key}: {m}")
    return errors


def run_case(context, scene, reference, *, pipeline="micro", heavy=False, capacity=0,
             requested=VIEWS, expected_size=VIEWS, policy="eager_split", rejection=None,
             graph=False, graph_cache=None, background=None, require_replay=True):
    plan, initial, cameras = scene
    args = SimpleNamespace(
        bsz=VIEWS * context.world_size, tide_camera_microbatch=requested, tide_pair_capacity=capacity,
        tide_cuda_graph="render_loss_backward" if graph else "off",
        tide_pair_overflow_policy=policy, tide_tile_schedule="heavy_first" if heavy else "off",
        tide_forward_pipeline=pipeline, paper_resident_capacity_blocks=context.world_size,
        gaussian_block_size=BLOCK, log_folder=os.environ.get("TIDE_SMOKE_OUTPUT", "."),
        _tide_distributed_context=context,
    )
    model, storage = resident_fixture(context, initial, args)
    if graph_cache is not None:
        model._tide_cuda_graph_cache = graph_cache
    if heavy is None:
        # Exercise the backend's actual default, including its ABI check.
        prepare_distributed_gsplat(context)
        check(torch._tide_tile_schedule == "heavy_first", "unexpected default tile schedule")
        args.tide_tile_schedule = torch._tide_tile_schedule
        heavy = True
    else:
        prepare_distributed_gsplat(context, tile_schedule=args.tide_tile_schedule)
    targets = {id(c.original_image): c.global_idx for c in cameras}
    leaves, images, camera_ids, schedules = {}, [], [], []
    active, loss, schedule = engine._active_leaves, engine.torch_compiled_loss, _wrapper.tile_pair_schedule

    def record_leaves(*pos, **kw):
        values = active(*pos, **kw)
        leaves.update(values)
        return values

    def record_loss(image, target):
        # Micro Pipeline independently warms the loss on a leaf of zeros.
        if not image.is_leaf and id(target) in targets:
            images.append(image.detach().clone())
            camera_ids.append(targets[id(target)])
        return loss(image, target)

    def record_schedule(*pos, **kw):
        result = schedule(*pos, **kw)
        if not torch.cuda.is_current_stream_capturing():
            schedules.append(result)
        return result

    graph_call = engine.PixelGraphStep.__call__

    def record_graph(step, *pos, **kw):
        result = graph_call(step, *pos, **kw)
        if step.gradients is not None:
            images.extend(image.permute(2, 0, 1).clone() for image in result[0])
            camera_ids.extend(targets[id(target)] for target in step.targets)
        return result

    with patch.object(engine, "_active_leaves", record_leaves), \
         patch.object(engine, "torch_compiled_loss", record_loss), \
         patch.object(engine.PixelGraphStep, "__call__", record_graph), \
         patch.object(_wrapper, "tile_pair_schedule", record_schedule):
        try:
            losses, indices, rows = engine.train_distributed_tide_batch(
                gaussians=model, scene=None, batched_cameras=cameras, background=background,
                storage_adapter=storage, plan=plan, context=context,
            )
        except RuntimeError as exc:
            if not rejection or not all(part in str(exc) for part in rejection):
                raise
            check(not images and not hasattr(model, "_tide_global_optimizer_step"), str(exc))
            return None, dict(rank=context.rank, rejected=str(exc))
    check(not rejection, "expected a synchronized rejection before rendering")
    step = model._tide_distributed_last_step
    check(camera_ids == plan.rank_camera_ids[context.rank], camera_ids)
    check(indices == list(range(VIEWS)) and len(losses) == VIEWS, indices)
    check(rows == step["collective_participation_rows"] == len(initial["xyz"]), step)
    check(step["requested_microbatch"] == requested and step["effective_microbatch"] == expected_size, step)
    check(step["pair_overflow_fallback"] == int(expected_size != requested), step)
    check(step["pair_upper_bound"] == BLOCK * context.world_size * expected_size, step)
    check(step["touched_rows"] > 0 and step["updated_block_ids"] == [context.rank], step)
    check(model._tide_global_optimizer_step == 1, step)
    adam = model._paper_gpu_resident_optimizer
    check(adam._slot_steps[adam._block_to_slot[context.rank]] == 1, "expected one Adam step")
    cache = model._tide_cuda_graph_cache
    if graph:
        check(step["cuda_graph_fixed_shape_supported"], "local pixel boundary missing")
        check(cache.capture_failures == 0, cache.last_error)
        if expected_size == requested and require_replay:
            check(cache.capture_count > 0 and cache.replay_count > 0, step)
        elif expected_size != requested:
            check(cache.capture_count == cache.replay_count == 0, step)
    reordered = None if graph else check_tiles(schedules, expected_size, heavy)
    results = dict(image=torch.stack(images), loss=torch.stack(losses))
    max_residual = 0.0
    for name, attribute, _, _ in GPUResidentAdam.COMPONENT_SPECS:
        results[f"grad/{name}"] = leaves[name].grad.detach()
        current = getattr(model, attribute).detach()
        results[f"param/{name}"] = current
        results[f"update/{name}"] = current - initial[name]
        max_residual = max(max_residual, verify_first_step(
            initial[name], results[f"grad/{name}"], current, args.bsz,
        ))
    errors = compare(results, reference)
    return results, dict(rank=context.rank, cameras=camera_ids, capacity=capacity,
                         rows=int(rows), microbatch=step["effective_microbatch"],
                         fallback=step["pair_overflow_fallback"], bound=step["pair_upper_bound"],
                         reordered_views=reordered, touched=step["touched_rows"],
                         graph={k: v for k, v in step.items() if k.startswith("cuda_graph_")},
                         adam_steps=model._tide_global_optimizer_step,
                         adam_formula_max_residual=max_residual, max_abs=errors)


def main():
    if int(os.environ.get("WORLD_SIZE", 0)) != 2:
        raise RuntimeError("Launch this check with torchrun on two GPUs")
    context = DistributedContext.initialize(SimpleNamespace(
        tide_distributed_mode="gaussian_sharded", tide_forward_pipeline="micro",
    ))
    try:
        general_utils.set_img_size(HEIGHT, WIDTH)
        scene = make_scene(context)
        # At two ranks only rank 1 would overflow this capacity (256 <= 384 < 768).
        two = BLOCK * context.world_size * 2
        cases = [
            ("baseline", dict(pipeline="off")),
            ("heavy_first", dict(pipeline="off", heavy=True)),
            ("eager_split", dict(pipeline="off", capacity=two, expected_size=2)),
            ("micro", dict()),
            ("micro_heavy", dict(heavy=None)),
            ("micro_split", dict(capacity=two, expected_size=2)),
            ("micro_heavy_split", dict(heavy=True, capacity=two // 2, expected_size=1)),
            ("micro_dynamic_eager", dict(capacity=1, expected_size=1)),
            ("overflow_error", dict(capacity=two, policy="error",
                                    rejection=("projection pair capacity resolution", "OverflowError"))),
            ("different_capacity", dict(capacity=two + context.rank,
                                        rejection=("Distributed ranks disagree", "pair_capacity"))),
            ("different_policy", dict(policy="error" if context.rank else "eager_split",
                                      rejection=("Distributed ranks disagree", "pair_overflow_policy"))),
            ("after_error", dict(capacity=two * 2)),
        ]
        graph_checks = os.environ.get("TIDE_SMOKE_GRAPH") == "1"
        if graph_checks:
            shared = engine.FixedShapeCudaGraphCache(enabled=True)
            background = torch.tensor([0.05, 0.1, 0.15], device=scene[1]["xyz"].device)
            cases.extend([
                ("graph_overflow", dict(graph=True, capacity=two, expected_size=2)),
                ("off_pipeline_reference", dict(pipeline="off", requested=1, expected_size=1)),
                ("graph_off_pipeline", dict(graph=True, pipeline="off", requested=1, expected_size=1)),
                ("micro_reference", dict(requested=1, expected_size=1)),
                ("graph_micro", dict(graph=True, requested=1, expected_size=1)),
                ("heavy_reference", dict(heavy=True, requested=1, expected_size=1)),
                *((f"heavy_repeat_{i}", dict(heavy=True, requested=1, expected_size=1)) for i in range(5)),
                ("graph_micro_heavy", dict(graph=True, heavy=True, requested=1, expected_size=1)),
                # A local graph miss must keep the same C2 columns as its peer.
                ("mixed_graph_eager", dict(graph=context.rank == 1, heavy=True,
                                           requested=1, expected_size=1)),
                ("background_reference", dict(background=background, requested=2, expected_size=2)),
                ("background_split", dict(background=background, capacity=two, expected_size=2)),
                ("off_background_split", dict(pipeline="off", background=background,
                                              capacity=two, expected_size=2)),
                *((f"background_repeat_{i}", dict(background=background, requested=2,
                                                  expected_size=2)) for i in range(5)),
                ("graph_background", dict(graph=True, graph_cache=shared, background=background,
                                          requested=2, expected_size=2, require_replay=False)),
                ("new_views_reference", dict(background=background, requested=2, expected_size=2)),
                ("graph_new_views", dict(graph=True, graph_cache=shared, background=background,
                                         requested=2, expected_size=2)),
            ])
        reference = None
        summary = {}
        for name, options in cases:
            if name.endswith("_reference"):
                reference = None
            if name == "new_views_reference":
                initial, cameras = scene[1:]
                initial["xyz"][::4, 2] = -2.0  # change visibility and the number of sorted IDs
                initial["features_dc"].mul_(0.75)
                background.add_(0.15)
                for camera in cameras:
                    camera.world_view_transform[3, 0] -= 0.04
                    camera.original_image = 255.0 - camera.original_image
                previous_replays = shared.replay_count
            if context.is_rank0:
                print(f"BEGIN {name} world={context.world_size}", flush=True)
            try:
                result, row = run_case(context, scene, reference, **options)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                result, row = None, dict(rank=context.rank, failure=repr(exc))
            peers = context.all_gather_object(row, group=context.error_group)
            check(not any("failure" in peer for peer in peers), (name, peers))
            if "rejection" in options:
                check(len({peer["rejected"] for peer in peers}) == 1, peers)
            else:
                if name == "graph_new_views":
                    check(shared.replay_count >= previous_replays + 2, "views did not reuse the graph")
                check([idx for peer in peers for idx in peer["cameras"]] == scene[0].global_camera_ids, peers)
                check(len({peer["microbatch"] for peer in peers}) == 1, peers)
                if reference is None:
                    reference = result
            summary[name] = peers
            if context.is_rank0:
                print("PASS", name, json.dumps(peers, sort_keys=True), flush=True)
        context.barrier()
        if context.is_rank0 and os.environ.get("TIDE_SMOKE_OUTPUT"):
            output = Path(os.environ["TIDE_SMOKE_OUTPUT"]) / f"pair-{context.world_size}gpu.json"
            output.write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        context.close()


if __name__ == "__main__":
    main()
