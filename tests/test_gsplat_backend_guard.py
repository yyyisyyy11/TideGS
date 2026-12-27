import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


_installed_fake_torch = False
try:
    import torch  # noqa: F401
except ModuleNotFoundError:
    sys.modules["torch"] = types.SimpleNamespace()
    _installed_fake_torch = True


MODULE_PATH = (
    Path(__file__).parents[1]
    / "strategies"
    / "tide_engine"
    / "gsplat_backend.py"
)
SPEC = importlib.util.spec_from_file_location("gsplat_backend_under_test", MODULE_PATH)
BACKEND = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BACKEND)
if _installed_fake_torch:
    sys.modules.pop("torch", None)


def _unpatched_rasterization():
    return None


def _distributed_rasterization(*, distributed=False):
    image_ids = camera_ids = None
    image_ids = camera_ids
    return image_ids


def _patched_rasterization():
    _tide_projection_events = None
    return _tide_projection_events


def _tile_patched_rasterization():
    _tide_owner_tile_survivor_mask = None
    _tide_tile_contribution_mask = None
    _tide_original_projection_radii = None
    _tide_radius_mask = None
    return (
        _tide_owner_tile_survivor_mask,
        _tide_tile_contribution_mask,
        _tide_original_projection_radii,
        _tide_radius_mask,
    )


class _Event:
    def __init__(self, elapsed=0.0):
        self.elapsed = float(elapsed)
        self.synchronized = False

    def synchronize(self):
        self.synchronized = True

    def elapsed_time(self, other):
        return other.elapsed


class GsplatBackendGuardTest(unittest.TestCase):
    def setUp(self):
        BACKEND.require_distributed_gsplat.cache_clear()
        self.addCleanup(BACKEND.require_distributed_gsplat.cache_clear)

    def gsplat(self, **kwargs):
        return types.SimpleNamespace(
            __version__="1.5.3", rasterization=_distributed_rasterization, **kwargs
        )

    def test_identity_hit_skips_version_and_signature_checks(self):
        gsplat = self.gsplat()
        with mock.patch.dict(sys.modules, {"gsplat": gsplat}):
            self.assertIs(BACKEND.require_distributed_gsplat(), gsplat)
            with (
                mock.patch.object(BACKEND, "_version_tuple") as version,
                mock.patch.object(BACKEND.inspect, "signature") as signature,
                mock.patch.object(BACKEND.inspect, "getsource") as source,
            ):
                self.assertIs(BACKEND.require_distributed_gsplat(), gsplat)
            version.assert_not_called()
            signature.assert_not_called()
            source.assert_not_called()

    def test_module_callable_and_version_changes_trigger_revalidation(self):
        gsplat = self.gsplat()
        with (
            mock.patch.dict(sys.modules, {"gsplat": gsplat}),
            mock.patch.object(BACKEND, "_version_tuple", wraps=BACKEND._version_tuple) as version,
            mock.patch.object(BACKEND.inspect, "signature", wraps=BACKEND.inspect.signature) as signature,
        ):
            BACKEND.require_distributed_gsplat()
            replacement = self.gsplat()
            # Equal SimpleNamespaces still require identity-based invalidation.
            sys.modules["gsplat"] = replacement
            self.assertIs(BACKEND.require_distributed_gsplat(), replacement)

            def rasterization(*, distributed=False):
                image_ids = camera_ids = None
                image_ids = camera_ids
                return image_ids

            replacement.rasterization = rasterization
            self.assertIs(BACKEND.require_distributed_gsplat(), replacement)
            replacement.__version__ = "1.5.4"
            self.assertIs(BACKEND.require_distributed_gsplat(), replacement)
            self.assertEqual(version.call_count, 4)
            self.assertEqual(signature.call_count, 4)

    def test_failed_revalidation_preserves_successful_cache(self):
        for change, message in (
            ("module", "requires gsplat"),
            ("version", "requires gsplat"),
            ("signature", "no distributed parameter"),
            ("patch", "unsafe packed"),
        ):
            with self.subTest(change=change):
                BACKEND.require_distributed_gsplat.cache_clear()
                gsplat = self.gsplat()
                with mock.patch.dict(sys.modules, {"gsplat": gsplat}):
                    BACKEND.require_distributed_gsplat()
                    if change == "module":
                        sys.modules["gsplat"] = types.SimpleNamespace(__version__="1.0")
                    elif change == "version":
                        gsplat.__version__ = "1.0"
                    elif change == "signature":
                        gsplat.rasterization = _unpatched_rasterization
                    else:
                        gsplat.rasterization = lambda distributed=False: None
                    for _ in range(2):
                        with self.assertRaisesRegex(RuntimeError, message):
                            BACKEND.require_distributed_gsplat()
                    sys.modules["gsplat"] = gsplat
                    gsplat.__version__ = "1.5.3"
                    gsplat.rasterization = _distributed_rasterization
                    with (
                        mock.patch.object(BACKEND, "_version_tuple") as version,
                        mock.patch.object(BACKEND.inspect, "signature") as signature,
                    ):
                        self.assertIs(BACKEND.require_distributed_gsplat(), gsplat)
                    version.assert_not_called()
                    signature.assert_not_called()

    def test_source_cache_handles_unhashable_identity_and_errors(self):
        first = types.SimpleNamespace()
        second = types.SimpleNamespace()
        error = OSError("unavailable")
        with mock.patch.object(BACKEND.inspect, "getsource", side_effect=["source", error]) as source:
            self.assertEqual(BACKEND._rasterization_source_state(first), "source")
            self.assertEqual(BACKEND._rasterization_source_state(first), "source")
            self.assertIs(BACKEND._rasterization_source_state(second), error)
            self.assertIs(BACKEND._rasterization_source_state(second), error)
            self.assertEqual(source.call_count, 2)

    def test_uninspectable_source_preserves_each_guard_error(self):
        gsplat = self.gsplat()
        error = TypeError("unavailable")
        guards = (
            (BACKEND._require_projection_timing_fix, "Detailed TideGS metrics"),
            (BACKEND._require_owner_projection_survivor_fix, "Gradient-zero profiling"),
            (BACKEND._require_tile_contribution_fix, "Tile-contribution masking"),
            (BACKEND._require_partial_gradient_fix, "Partial-gradient metrics"),
        )
        with mock.patch.object(BACKEND.inspect, "getsource", side_effect=error) as source:
            BACKEND._require_packed_distributed_fix(gsplat, (1, 5, 3))
            for guard, message in guards:
                with self.assertRaisesRegex(RuntimeError, message) as caught:
                    guard(gsplat)
                self.assertIs(caught.exception.__cause__, error)
            source.assert_called_once_with(gsplat.rasterization)

    def test_cache_clear_resets_gate_and_source(self):
        gsplat = self.gsplat()
        with (
            mock.patch.dict(sys.modules, {"gsplat": gsplat}),
            mock.patch.object(BACKEND.inspect, "getsource", wraps=BACKEND.inspect.getsource) as source,
            mock.patch.object(BACKEND, "_version_tuple", wraps=BACKEND._version_tuple) as version,
        ):
            BACKEND.require_distributed_gsplat()
            BACKEND.require_distributed_gsplat.cache_clear()
            BACKEND.require_distributed_gsplat()
            self.assertEqual(version.call_count, 2)
            self.assertEqual(source.call_count, 2)

    def test_prepare_reads_source_once_for_all_five_guards(self):
        gsplat = self.gsplat()
        source_text = "\n".join((
            BACKEND.PACKED_DISTRIBUTED_FIX,
            BACKEND.PROJECTION_TIMING_FIX,
            BACKEND.OWNER_PROJECTION_SURVIVOR_FIX,
            *BACKEND.TILE_CONTRIBUTION_FIXES,
            BACKEND.PARTIAL_GRADIENT_FIX,
            BACKEND.PARTIAL_GRADIENT_CONTEXT,
        ))
        context = types.SimpleNamespace(
            world_size=1, rank=0, broadcast_object=lambda value, src: value
        )
        with (
            mock.patch.dict(sys.modules, {
                "gsplat": gsplat,
                "clm_kernels": types.SimpleNamespace(tile_contribution_mask=object()),
            }),
            mock.patch.object(BACKEND, "torch", types.SimpleNamespace()),
            mock.patch.object(BACKEND, "require_gsplat_cuda_backend",
                              return_value=types.SimpleNamespace(TIDE_TILE_SCHEDULE_ABI_VERSION=1)) as cuda,
            mock.patch.object(BACKEND.inspect, "getsource", return_value=source_text) as source,
        ):
            BACKEND.prepare_distributed_gsplat(
                context, enable_timing=True, enable_grad_zero_metrics=True,
                enable_partial_grad_metrics=True, tile_contribution_mode="on",
            )
            source.assert_called_once_with(gsplat.rasterization)
            cuda.assert_called_once_with()

    def test_heavy_first_requires_patched_cuda_but_off_accepts_legacy(self):
        context = types.SimpleNamespace(
            world_size=1, rank=0, broadcast_object=lambda value, src: value
        )
        backend = types.SimpleNamespace()
        with (
            mock.patch.dict(sys.modules, {"gsplat": self.gsplat()}),
            mock.patch.object(BACKEND, "torch", types.SimpleNamespace()),
            mock.patch.object(BACKEND, "require_gsplat_cuda_backend", return_value=backend),
        ):
            with self.assertRaisesRegex(RuntimeError, "heavy_first.*rebuilding.*--tide_tile_schedule off"):
                BACKEND.prepare_distributed_gsplat(context)
            BACKEND.prepare_distributed_gsplat(context, tile_schedule="off")
            self.assertEqual(BACKEND.torch._tide_tile_schedule, "off")
            backend.TIDE_TILE_SCHEDULE_ABI_VERSION = 1
            BACKEND.prepare_distributed_gsplat(context)
            self.assertEqual(BACKEND.torch._tide_tile_schedule, "heavy_first")
            BACKEND.prepare_distributed_gsplat(context, tile_schedule="off")
            self.assertEqual(BACKEND.torch._tide_tile_schedule, "off")

    def test_pipeline_timing_supports_new_and_legacy_constructors(self):
        class LegacyPipeline:
            def __init__(self, *, compute_stream, comm_stream, buffer_count,
                         capture_timeline, comm_worker, batch_index, deadline):
                self.buffer_count = buffer_count

        class TimingPipeline(LegacyPipeline):
            def __init__(self, *, enable_timing, **kwargs):
                super().__init__(**kwargs)
                self.enable_timing = enable_timing

        for pipeline_type in (LegacyPipeline, TimingPipeline):
            for enable_timing in (None, False, True):
                with self.subTest(pipeline=pipeline_type, timing=enable_timing):
                    # Match the pinned tree's **kwargs forwarding factory.
                    def factory(**kwargs):
                        return pipeline_type(**kwargs)

                    gsplat = self.gsplat(distributed_rasterization_pipeline=factory)
                    module = types.SimpleNamespace(DistributedRasterizationPipeline=pipeline_type)
                    with (
                        mock.patch.dict(sys.modules, {"gsplat": gsplat}),
                        mock.patch.object(BACKEND.inspect, "getmodule", return_value=module),
                    ):
                        kwargs = {} if enable_timing is None else {"enable_timing": enable_timing}
                        pipeline = BACKEND.distributed_rasterization_pipeline(**kwargs)
                    self.assertEqual(pipeline.buffer_count, 2)
                    if pipeline_type is TimingPipeline:
                        self.assertIs(pipeline.enable_timing, enable_timing is not False)

    def test_detailed_metrics_reject_missing_projection_patch(self):
        gsplat = types.SimpleNamespace(rasterization=_unpatched_rasterization)
        with self.assertRaisesRegex(RuntimeError, "projection timing patch"):
            BACKEND._require_projection_timing_fix(gsplat)

    def test_detailed_metrics_accept_projection_patch(self):
        gsplat = types.SimpleNamespace(rasterization=_patched_rasterization)
        BACKEND._require_projection_timing_fix(gsplat)

    def test_tile_mask_rejects_incomplete_patch(self):
        gsplat = types.SimpleNamespace(rasterization=_unpatched_rasterization)
        with self.assertRaisesRegex(RuntimeError, "tile-mask patch"):
            BACKEND._require_tile_contribution_fix(gsplat)

    def test_tile_mask_accepts_complete_patch(self):
        gsplat = types.SimpleNamespace(rasterization=_tile_patched_rasterization)
        BACKEND._require_tile_contribution_fix(gsplat)

    def test_projection_elapsed_time_is_nonnegative(self):
        start = _Event()
        end = _Event(3.5)
        self.assertEqual(
            BACKEND.projection_elapsed_ms(
                {BACKEND.PROJECTION_TIMING_FIX: (start, end)}
            ),
            3.5,
        )
        self.assertTrue(end.synchronized)


if __name__ == "__main__":
    unittest.main()
