"""Final-delta clipping is opt-in, per component LR, and state-independent."""
import argparse
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from arguments import AuxiliaryParams, _apply_pure_ssd_release_defaults, _validate_adam_update_clip
from strategies.tide_engine.gpu_resident_optimizer import (
    GPUResidentAdam, triton,
)
from tests.test_gpu_resident_optimizer import _CpuManager, _Gaussians


def engine_factory():
    # Load the actual factory body without unrelated renderer/CUDA extensions.
    path = Path(__file__).resolve().parents[1]/'strategies/tide_engine/engine.py'
    definition = next(node for node in ast.parse(path.read_text()).body
                      if isinstance(node, ast.FunctionDef) and node.name == 'get_gpu_resident_optimizer')
    calls = []

    def make(kind, kwargs):
        calls.append((kind, dict(kwargs)))
        return kind(**dict(kwargs, device='cpu'))

    namespace = {'math': math,
                 'GPUResidentAdam': lambda **kwargs: make(GPUResidentAdam, kwargs)}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['get_gpu_resident_optimizer'], calls


class AdamUpdateClipTest(unittest.TestCase):
    @staticmethod
    def component_case(k=None, lr=.1, device='cpu'):
        options = {} if k is None else {'update_clip_lr_multiple': k}
        optimizer = GPUResidentAdam(device=device, **options)
        optimizer._bias_correction1 = torch.ones(1, device=device)
        optimizer._denom_scale = torch.ones(1, device=device)
        param = torch.ones(4, 1, device=device)
        grad = torch.zeros_like(param)
        m = torch.tensor([[10.], [-10.], [.2], [-.2]], device=device)
        v = torch.full_like(m, 2.)
        rows = torch.arange(4, device=device)
        slots = torch.zeros(4, dtype=torch.long, device=device)
        optimizer._component_step(param=param, grad=grad, exp_avg=m, exp_avg_sq=v,
            local_rows=rows, state_rows=rows, state_slots=slots,
            learning_rate=lr, beta1=.5, beta2=.5, eps=0., width=1)
        return optimizer, param, grad, m, v

    def test_both_directions_clip_but_small_updates_and_moments_are_preserved(self):
        plain, p0, g0, m0, v0 = self.component_case()
        clipped, p1, g1, m1, v1 = self.component_case(2.)
        try:
            torch.testing.assert_close(p0, torch.tensor([[.5], [1.5], [.99], [1.01]]), rtol=0, atol=0)
            torch.testing.assert_close(p1, torch.tensor([[.8], [1.2], [.99], [1.01]]), rtol=0, atol=0)
            torch.testing.assert_close(m1, m0, rtol=0, atol=0)
            torch.testing.assert_close(v1, v0, rtol=0, atol=0)
            torch.testing.assert_close(g1, g0, rtol=0, atol=0)
            torch.testing.assert_close(m1, torch.tensor([[5.], [-5.], [.1], [-.1]]), rtol=0, atol=0)
            torch.testing.assert_close(v1, torch.ones(4, 1), rtol=0, atol=0)
        finally:
            plain.close()
            clipped.close()

    def test_default_and_explicit_zero_are_exactly_equal(self):
        implicit, *a = self.component_case()
        explicit, *b = self.component_case(0.)
        try:
            self.assertEqual(implicit.update_clip_lr_multiple, 0.)
            for x, y in zip(a, b):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
        finally:
            implicit.close()
            explicit.close()

    def test_component_lr_scales_limit_and_zero_lr_keeps_parameters(self):
        for lr in (0., .04, .4):
            optimizer, param, _, _, _ = self.component_case(2., lr)
            try:
                limit = 2*lr
                expected = torch.tensor([[1.-limit], [1.+limit], [1.-lr*.1], [1.+lr*.1]])
                torch.testing.assert_close(param, expected, rtol=0, atol=1e-7)
            finally:
                optimizer.close()

    def test_real_step_uses_each_component_lr_without_changing_state_or_steps(self):
        rows = 2
        manager = _CpuManager([(10, slice(0, rows))])
        lrs = [0., .4, .04, .008, .02, .001]
        params = {name: torch.zeros(rows, width) for name, _, width, _ in GPUResidentAdam.COMPONENT_SPECS}
        betas = (.9**64, .999**64)
        plain_model = _Gaussians(manager, params, lrs, betas=betas, eps=1.25e-16)
        clip_model = _Gaussians(manager, params, lrs, betas=betas, eps=1.25e-16)
        gradients = {name: torch.stack((torch.full((width,), 64.), torch.full((width,), -64.)))
                     for name, _, width, _ in GPUResidentAdam.COMPONENT_SPECS}
        plain = GPUResidentAdam(batch_size=64, block_size=rows, device='cpu')
        clipped = GPUResidentAdam(batch_size=64, block_size=rows, device='cpu', update_clip_lr_multiple=.25)
        try:
            for optimizer, model in ((plain, plain_model), (clipped, clip_model)):
                optimizer.set_resident_blocks([10])
                optimizer.step(1, model, torch.arange(rows), gradients)
            for name, attr, width, index in GPUResidentAdam.COMPONENT_SPECS:
                expected = torch.stack((torch.full((width,), -.25*lrs[index]), torch.full((width,), .25*lrs[index])))
                torch.testing.assert_close(getattr(clip_model, attr).detach(), expected, rtol=0, atol=2e-8)
                torch.testing.assert_close(clipped._exp_avg[name], plain._exp_avg[name], rtol=0, atol=0)
                torch.testing.assert_close(clipped._exp_avg_sq[name], plain._exp_avg_sq[name], rtol=0, atol=0)
            self.assertEqual(clipped._slot_steps, plain._slot_steps)
        finally:
            plain.close()
            clipped.close()

    def test_invalid_constructor_values_are_rejected(self):
        for value in (-1., float('nan'), float('inf'), -float('inf')):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'finite and non-negative'):
                GPUResidentAdam(device='cpu', update_clip_lr_multiple=value)

    def test_nan_is_not_repaired_by_clipping(self):
        optimizer = GPUResidentAdam(device='cpu', update_clip_lr_multiple=2.)
        try:
            optimizer._bias_correction1 = optimizer._denom_scale = torch.ones(1)
            param = torch.ones(1, 1)
            avg = torch.full_like(param, float('nan'))
            optimizer._vectorized_component_step(param, torch.zeros_like(param), avg, torch.ones_like(param),
                torch.tensor([0]), torch.tensor([0]), torch.tensor([0]), .1, .5, .5, 1e-8)
            self.assertTrue(torch.isnan(param).all())
            self.assertTrue(torch.isnan(avg).all())
        finally:
            optimizer.close()

    @unittest.skipUnless(torch.cuda.is_available() and triton is not None, 'CUDA and Triton required')
    def test_cuda_kernel_matches_cpu_clipping_and_moments(self):
        for k in (0., 2.):
            cpu, *expected = self.component_case(k)
            gpu, *actual = self.component_case(k, device='cuda')
            try:
                for x, y in zip(actual, expected):
                    torch.testing.assert_close(x.cpu(), y, rtol=1e-6, atol=1e-7)
            finally:
                cpu.close()
                gpu.close()


class AdamUpdateClipWiringTest(unittest.TestCase):
    def test_cli_default_zero_and_explicit_value(self):
        parser = argparse.ArgumentParser()
        AuxiliaryParams(parser)
        self.assertEqual(parser.parse_args([]).tide_adam_update_clip_lr_multiple, 0.)
        self.assertEqual(parser.parse_args(['--tide_adam_update_clip_lr_multiple', '4.1']).tide_adam_update_clip_lr_multiple, 4.1)

    def test_engine_passes_adam_option_and_reuses_optimizer(self):
        factory, calls = engine_factory()
        model = SimpleNamespace(args=SimpleNamespace(tide_adam_update_clip_lr_multiple=2.))
        optimizer = factory(model, batch_size=64)
        try:
            self.assertEqual(optimizer.update_clip_lr_multiple, 2.)
            self.assertEqual(calls[0][1]['update_clip_lr_multiple'], 2.)
            self.assertIs(factory(model, batch_size=64), optimizer)
            self.assertEqual(len(calls), 1)
            model.args.tide_adam_update_clip_lr_multiple = 3.
            with self.assertRaisesRegex(RuntimeError, 'Cannot change the Adam update clip'):
                factory(model, batch_size=64)
        finally:
            optimizer.close()

    def test_engine_default_retains_adam_constructor_behavior(self):
        for algorithm in ('adam',):
            factory, calls = engine_factory()
            model = SimpleNamespace(args=SimpleNamespace(paper_optimizer_algorithm=algorithm))
            optimizer = factory(model, batch_size=64)
            try:
                self.assertNotIn('update_clip_lr_multiple', calls[0][1])
                self.assertEqual(optimizer.update_clip_lr_multiple, 0.)
                self.assertIsInstance(optimizer, GPUResidentAdam)
            finally:
                optimizer.close()

    def test_engine_rejects_invalid_or_non_adam_configuration(self):
        for value in (-1., float('nan'), float('inf')):
            factory, calls = engine_factory()
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'finite and non-negative'):
                factory(SimpleNamespace(args=SimpleNamespace(tide_adam_update_clip_lr_multiple=value)), 64)
            self.assertEqual(calls, [])
        factory, calls = engine_factory()
        with self.assertRaisesRegex(RuntimeError, 'Unsupported resident optimizer'):
            factory(SimpleNamespace(args=SimpleNamespace(paper_optimizer_algorithm='unsupported', tide_adam_update_clip_lr_multiple=2.)), 64)
        self.assertEqual(calls, [])

    def test_argument_validation_rejects_silent_unsupported_paths(self):
        supported = dict(tide_adam_update_clip_lr_multiple=2., paper_optimizer_algorithm='adam',
                         paper_optimizer_backend='gpu_resident', ssd_execution_mode='paper', use_ssd_offload=True)
        args = SimpleNamespace(**supported)
        _validate_adam_update_clip(args)
        self.assertEqual(args.tide_adam_update_clip_lr_multiple, 2.)
        for replacement, expected in (({'paper_optimizer_backend':'cpu'}, 'gpu_resident'),
                                      ({'paper_optimizer_algorithm':'unsupported'}, 'only for Adam'),
                                      ({'ssd_execution_mode':'fast_ram'}, 'paper SSD'),
                                      ({'use_ssd_offload':False}, 'paper SSD')):
            with self.subTest(replacement=replacement), self.assertRaisesRegex(ValueError, expected):
                _validate_adam_update_clip(SimpleNamespace(**dict(supported, **replacement)))
        for value in (-1., float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'finite and non-negative'):
                _validate_adam_update_clip(SimpleNamespace(tide_adam_update_clip_lr_multiple=value))

    def test_default_and_pure_ssd_release_default_validation(self):
        disabled = SimpleNamespace()
        _validate_adam_update_clip(disabled)
        self.assertEqual(disabled.tide_adam_update_clip_lr_multiple, 0.)
        args = SimpleNamespace(pure_ssd_offload=True, tide_adam_update_clip_lr_multiple=2.)
        _apply_pure_ssd_release_defaults(args)
        _validate_adam_update_clip(args)
        self.assertEqual(args.paper_optimizer_backend, 'gpu_resident')


if __name__ == '__main__':
    unittest.main()
