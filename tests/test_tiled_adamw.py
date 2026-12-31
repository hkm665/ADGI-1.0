import unittest

import torch

from adgi.tiled_adamw import TiledAdamW


class TiledAdamWTests(unittest.TestCase):
    def _compare(self, dtype, eps, tile_size):
        torch.manual_seed(20261231)
        initial = torch.randn(7, 11, dtype=dtype)
        standard_param = torch.nn.Parameter(initial.clone())
        tiled_param = torch.nn.Parameter(initial.clone())
        kwargs = dict(lr=2e-3, betas=(0.85, 0.97), eps=eps, weight_decay=0.013)
        standard = torch.optim.AdamW([standard_param], **kwargs)
        tiled = TiledAdamW([tiled_param], tile_size=tile_size, **kwargs)

        for step in range(5):
            grad = torch.randn_like(initial)
            if step == 2:
                grad.mul_(0.125)
            standard.zero_grad(set_to_none=True)
            tiled.zero_grad(set_to_none=True)
            standard_param.grad = grad.clone()
            tiled_param.grad = grad.clone()
            standard.step()
            tiled.step()

            atol, rtol = ((2e-6, 2e-6) if dtype == torch.float32 else (2e-2, 2e-2))
            self.assertTrue(torch.isfinite(standard_param).all())
            self.assertTrue(torch.isfinite(tiled_param).all())
            self.assertTrue(torch.allclose(
                standard_param.float(), tiled_param.float(), atol=atol, rtol=rtol
            ), f"{dtype=} {tile_size=} {step=}")
            standard_state = standard.state[standard_param]
            tiled_state = tiled.state[tiled_param]
            self.assertEqual(standard_state["step"].item(), tiled_state["step"])
            self.assertTrue(torch.allclose(
                standard_state["exp_avg"].float(),
                tiled_state["exp_avg"].float(), atol=atol, rtol=rtol
            ))
            self.assertTrue(torch.allclose(
                standard_state["exp_avg_sq"].float(),
                tiled_state["exp_avg_sq"].float(), atol=atol, rtol=rtol
            ))

    def test_fp32_matches_standard_adamw_across_tile_boundaries(self):
        for tile_size in (1, 7, 32, 1000):
            with self.subTest(tile_size=tile_size):
                self._compare(torch.float32, 1e-8, tile_size)

    def test_direct_bf16_matches_standard_adamw_with_safe_epsilon(self):
        for tile_size in (1, 13, 64):
            with self.subTest(tile_size=tile_size):
                self._compare(torch.bfloat16, 1e-4, tile_size)


    def test_state_dict_resume_matches_uninterrupted_adamw_after_three_updates(self):
        torch.manual_seed(20270101)
        initial = torch.randn(9, 13, dtype=torch.float32)
        reference_param = torch.nn.Parameter(initial.clone())
        tiled_param = torch.nn.Parameter(initial.clone())
        resumed_param = torch.nn.Parameter(initial.clone())
        kwargs = dict(lr=7e-4, betas=(0.87, 0.995), eps=1e-8, weight_decay=0.021)
        reference = torch.optim.AdamW([reference_param], **kwargs)
        tiled = TiledAdamW([tiled_param], tile_size=17, **kwargs)

        gradients = [torch.randn_like(initial) for _ in range(6)]
        for grad in gradients[:3]:
            reference.zero_grad(set_to_none=True)
            tiled.zero_grad(set_to_none=True)
            reference_param.grad = grad.clone()
            tiled_param.grad = grad.clone()
            reference.step()
            tiled.step()

        resumed = TiledAdamW([resumed_param], tile_size=3, **kwargs)
        resumed_param.data.copy_(tiled_param.detach())
        resumed.load_state_dict(tiled.state_dict())
        self.assertEqual(resumed.param_groups[0]["tile_size"], 17)

        for grad in gradients[3:]:
            reference.zero_grad(set_to_none=True)
            resumed.zero_grad(set_to_none=True)
            reference_param.grad = grad.clone()
            resumed_param.grad = grad.clone()
            reference.step()
            resumed.step()

        self.assertTrue(torch.allclose(
            reference_param, resumed_param, atol=2e-6, rtol=2e-6
        ))
        for key in ("exp_avg", "exp_avg_sq"):
            self.assertTrue(torch.allclose(
                reference.state[reference_param][key],
                resumed.state[resumed_param][key],
                atol=2e-6, rtol=2e-6,
            ))
        self.assertEqual(
            reference.state[reference_param]["step"].item(),
            resumed.state[resumed_param]["step"],
        )

    def test_parameters_without_grad_are_not_initialized_or_updated(self):
        p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        opt = TiledAdamW([p], tile_size=1)
        before = p.detach().clone()
        opt.step()
        self.assertTrue(torch.equal(p, before))
        self.assertEqual(len(opt.state), 0)

    def test_rejects_invalid_tile_size_and_sparse_gradients(self):
        p = torch.nn.Parameter(torch.ones(4))
        with self.assertRaisesRegex(ValueError, "positive"):
            TiledAdamW([p], tile_size=0)
        opt = TiledAdamW([p], tile_size=2)
        p.grad = torch.sparse_coo_tensor(
            torch.tensor([[0]]), torch.tensor([1.0]), size=(4,)
        )
        with self.assertRaisesRegex(RuntimeError, "sparse"):
            opt.step()


    def test_state_dict_resume_matches_uninterrupted_adamw(self):
        torch.manual_seed(20261230)
        initial = torch.randn(5, 9)
        standard_param = torch.nn.Parameter(initial.clone())
        tiled_param = torch.nn.Parameter(initial.clone())
        kwargs = dict(lr=1e-3, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.02)
        standard = torch.optim.AdamW([standard_param], **kwargs)
        tiled_first = TiledAdamW([tiled_param], tile_size=7, **kwargs)

        for _ in range(2):
            grad = torch.randn_like(initial)
            standard_param.grad = grad.clone()
            tiled_param.grad = grad.clone()
            standard.step()
            tiled_first.step()
            standard.zero_grad(set_to_none=True)
            tiled_first.zero_grad(set_to_none=True)

        resumed_param = torch.nn.Parameter(tiled_param.detach().clone())
        resumed = TiledAdamW([resumed_param], tile_size=11, **kwargs)
        resumed.load_state_dict(tiled_first.state_dict())

        for _ in range(3):
            grad = torch.randn_like(initial)
            standard_param.grad = grad.clone()
            resumed_param.grad = grad.clone()
            standard.step()
            resumed.step()
            standard.zero_grad(set_to_none=True)
            resumed.zero_grad(set_to_none=True)

        self.assertTrue(torch.allclose(standard_param, resumed_param, atol=2e-6, rtol=2e-6))
        standard_state = standard.state[standard_param]
        resumed_state = resumed.state[resumed_param]
        self.assertEqual(standard_state["step"].item(), resumed_state["step"])
        self.assertTrue(torch.allclose(standard_state["exp_avg"], resumed_state["exp_avg"], atol=2e-6, rtol=2e-6))
        self.assertTrue(torch.allclose(standard_state["exp_avg_sq"], resumed_state["exp_avg_sq"], atol=2e-6, rtol=2e-6))

    def test_rejects_nonfinite_hyperparameters_and_boolean_tile_size(self):
        p = torch.nn.Parameter(torch.ones(4))
        for kwargs in (
            {"lr": float("nan")},
            {"eps": float("inf")},
            {"weight_decay": float("nan")},
            {"betas": (0.9, float("nan"))},
            {"tile_size": True},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    TiledAdamW([p], **kwargs)


    def test_fp32_parameters_with_bf16_moment_storage_characterizes_drift(self):
        torch.manual_seed(20261231)
        initial = torch.randn(257, dtype=torch.float32)
        reference_param = torch.nn.Parameter(initial.clone())
        compressed_param = torch.nn.Parameter(initial.clone())
        kwargs = dict(lr=8e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        reference = torch.optim.AdamW([reference_param], **kwargs)
        compressed = TiledAdamW(
            [compressed_param], tile_size=31, state_dtype=torch.bfloat16, **kwargs
        )
        for step in range(100):
            grad = torch.randn_like(initial)
            if step % 10 == 0:
                grad.mul_(1e-3)
            reference.zero_grad(set_to_none=True)
            compressed.zero_grad(set_to_none=True)
            reference_param.grad = grad.clone()
            compressed_param.grad = grad.clone()
            reference.step()
            compressed.step()

        self.assertEqual(compressed.state[compressed_param]["exp_avg"].dtype, torch.bfloat16)
        self.assertEqual(compressed.state[compressed_param]["exp_avg_sq"].dtype, torch.bfloat16)
        self.assertEqual(compressed_param.dtype, torch.float32)
        self.assertTrue(torch.isfinite(compressed_param).all())
        self.assertTrue(torch.allclose(
            compressed_param, reference_param, atol=2e-3, rtol=2e-3
        ))
        for key in ("exp_avg", "exp_avg_sq"):
            compressed_state = compressed.state[compressed_param][key].float()
            reference_state = reference.state[reference_param][key]
            self.assertTrue(torch.isfinite(compressed_state).all())
            difference = compressed_state - reference_state
            relative_l2 = difference.norm() / reference_state.norm().clamp_min(1e-30)
            cosine = torch.nn.functional.cosine_similarity(
                compressed_state.reshape(1, -1), reference_state.reshape(1, -1)
            ).item()
            print(
                f"BF16-state characterization {key}: "
                f"relative_l2={relative_l2.item():.6g}, cosine={cosine:.8f}, "
                f"max_abs={difference.abs().max().item():.6g}"
            )
            # This test characterizes quantization drift; it intentionally does
            # not assert FP32 trajectory parity for BF16-stored moments.
            self.assertTrue(torch.isfinite(relative_l2))

    def test_explicit_fp32_state_matches_default_state_policy(self):
        torch.manual_seed(20261232)
        initial = torch.randn(19, 7)
        default_param = torch.nn.Parameter(initial.clone())
        explicit_param = torch.nn.Parameter(initial.clone())
        default = TiledAdamW([default_param], tile_size=23)
        explicit = TiledAdamW([explicit_param], tile_size=23, state_dtype=torch.float32)
        for _ in range(4):
            grad = torch.randn_like(initial)
            default_param.grad = grad.clone()
            explicit_param.grad = grad.clone()
            default.step()
            explicit.step()
            default.zero_grad(set_to_none=True)
            explicit.zero_grad(set_to_none=True)
        self.assertTrue(torch.equal(default_param, explicit_param))
        for key in ("exp_avg", "exp_avg_sq"):
            self.assertTrue(torch.equal(
                default.state[default_param][key], explicit.state[explicit_param][key]
            ))

    def test_rejects_nonfloating_state_dtype(self):
        parameter = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
        with self.assertRaisesRegex(TypeError, "state_dtype"):
            TiledAdamW([parameter], state_dtype=torch.int64)



    def test_bf16_moment_state_dtype_survives_checkpoint_restore(self):
        torch.manual_seed(20261233)
        initial = torch.randn(23, dtype=torch.float32)
        first_param = torch.nn.Parameter(initial.clone())
        resumed_param = torch.nn.Parameter(initial.clone())
        kwargs = dict(lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        first = TiledAdamW([first_param], tile_size=7, state_dtype=torch.bfloat16, **kwargs)
        for _ in range(3):
            first_param.grad = torch.randn_like(initial)
            first.step()
            first.zero_grad(set_to_none=True)

        resumed = TiledAdamW([resumed_param], tile_size=5, state_dtype=torch.bfloat16, **kwargs)
        resumed_param.data.copy_(first_param.detach())
        resumed.load_state_dict(first.state_dict())
        for key in ("exp_avg", "exp_avg_sq"):
            self.assertEqual(resumed.state[resumed_param][key].dtype, torch.bfloat16)

        gradients = [torch.randn_like(initial) for _ in range(4)]
        for grad in gradients:
            first_param.grad = grad.clone()
            resumed_param.grad = grad.clone()
            first.step()
            resumed.step()
            first.zero_grad(set_to_none=True)
            resumed.zero_grad(set_to_none=True)
        self.assertTrue(torch.equal(first_param, resumed_param))
        for key in ("exp_avg", "exp_avg_sq"):
            self.assertTrue(torch.equal(
                first.state[first_param][key], resumed.state[resumed_param][key]
            ))


    def test_rejects_unsupported_mixed_parameter_and_state_dtypes(self):
        cases = (
            (torch.float64, torch.bfloat16),
            (torch.bfloat16, torch.float32),
            (torch.float16, torch.bfloat16),
        )
        for parameter_dtype, state_dtype in cases:
            with self.subTest(parameter_dtype=parameter_dtype, state_dtype=state_dtype):
                parameter = torch.nn.Parameter(torch.ones(4, dtype=parameter_dtype))
                optimizer = TiledAdamW([parameter], state_dtype=state_dtype)
                parameter.grad = torch.ones_like(parameter)
                with self.assertRaisesRegex(ValueError, "FP32 parameters"):
                    optimizer.step()
                self.assertEqual(len(optimizer.state), 0)



    def test_bf16_moment_storage_across_gradient_scales(self):
        scales = (1.0, 1e-3, 1e-6, 1e-9)
        for scale in scales:
            with self.subTest(scale=scale):
                initial = torch.linspace(-0.5, 0.5, 128, dtype=torch.float32)
                reference_param = torch.nn.Parameter(initial.clone())
                compressed_param = torch.nn.Parameter(initial.clone())
                kwargs = dict(lr=3e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
                reference = torch.optim.AdamW([reference_param], **kwargs)
                compressed = TiledAdamW(
                    [compressed_param], tile_size=17,
                    state_dtype=torch.bfloat16, **kwargs
                )
                signs = torch.where(
                    torch.arange(128) % 2 == 0, 1.0, -1.0
                )
                for step in range(200):
                    grad = signs * (scale * (1.0 + (step % 11) * 0.013))
                    reference_param.grad = grad.clone()
                    compressed_param.grad = grad.clone()
                    reference.step()
                    compressed.step()
                    reference.zero_grad(set_to_none=True)
                    compressed.zero_grad(set_to_none=True)

                reference_m = reference.state[reference_param]["exp_avg"]
                compressed_m = compressed.state[compressed_param]["exp_avg"].float()
                reference_v = reference.state[reference_param]["exp_avg_sq"]
                compressed_v = compressed.state[compressed_param]["exp_avg_sq"].float()
                self.assertTrue(torch.isfinite(compressed_param).all())
                self.assertTrue(torch.isfinite(compressed_m).all())
                self.assertTrue(torch.isfinite(compressed_v).all())
                print(
                    f"BF16-state scale={scale:g}: "
                    f"param_max_abs={(compressed_param-reference_param).abs().max().item():.6g}, "
                    f"m_rel_l2={(compressed_m-reference_m).norm().item()/reference_m.norm().clamp_min(1e-30).item():.6g}, "
                    f"v_rel_l2={(compressed_v-reference_v).norm().item()/reference_v.norm().clamp_min(1e-30).item():.6g}, "
                    f"m_zero={int((compressed_m == 0).sum())}, "
                    f"v_zero={int((compressed_v == 0).sum())}"
                )



    def test_compare_fp16_and_bf16_moment_storage_across_gradient_scales(self):
        scales = (1.0, 1e-3, 1e-6, 1e-9)
        for scale in scales:
            for state_dtype in (torch.float16, torch.bfloat16):
                with self.subTest(scale=scale, state_dtype=state_dtype):
                    initial = torch.linspace(-0.5, 0.5, 128, dtype=torch.float32)
                    parameter = torch.nn.Parameter(initial.clone())
                    optimizer = TiledAdamW(
                        [parameter], lr=3e-4, betas=(0.9, 0.999),
                        eps=1e-8, weight_decay=0.0, tile_size=17,
                        state_dtype=state_dtype,
                    )
                    signs = torch.where(
                        torch.arange(128) % 2 == 0, 1.0, -1.0
                    )
                    for step in range(200):
                        parameter.grad = (
                            signs * (scale * (1.0 + (step % 11) * 0.013))
                        ).clone()
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    first = optimizer.state[parameter]["exp_avg"]
                    second = optimizer.state[parameter]["exp_avg_sq"]
                    self.assertTrue(torch.isfinite(parameter).all())
                    self.assertTrue(torch.isfinite(first).all())
                    self.assertTrue(torch.isfinite(second).all())
                    print(
                        f"moment-storage dtype={state_dtype} scale={scale:g}: "
                        f"m_zero={int((first == 0).sum())}, "
                        f"v_zero={int((second == 0).sum())}, "
                        f"m_bytes={first.numel()*first.element_size()}, "
                        f"v_bytes={second.numel()*second.element_size()}"
                    )



    def test_bf16_moment_storage_long_run_mixed_scale_sparse_gradients(self):
        torch.manual_seed(20261234)
        initial = torch.randn(512, dtype=torch.float32) * 0.1
        reference_param = torch.nn.Parameter(initial.clone())
        compressed_param = torch.nn.Parameter(initial.clone())
        kwargs = dict(lr=2e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        reference = torch.optim.AdamW([reference_param], **kwargs)
        compressed = TiledAdamW(
            [compressed_param], tile_size=64, state_dtype=torch.bfloat16, **kwargs
        )
        scales = torch.pow(
            torch.tensor(10.0),
            torch.linspace(-8.0, 0.0, initial.numel()),
        )
        snapshots = {}
        for step in range(5000):
            grad = torch.randn_like(initial) * scales
            # Emulate sparse row/feature activity with deterministic masking.
            if step % 4 != 0:
                grad[step % 4::4] = 0
            if step % 97 == 0:
                grad.mul_(1e-2)
            reference_param.grad = grad.clone()
            compressed_param.grad = grad.clone()
            reference.step()
            compressed.step()
            reference.zero_grad(set_to_none=True)
            compressed.zero_grad(set_to_none=True)
            if step + 1 in (100, 500, 1000, 2500, 5000):
                snapshots[step + 1] = (
                    reference.state[reference_param]["exp_avg_sq"].clone(),
                    compressed.state[compressed_param]["exp_avg_sq"].clone(),
                )

        for snapshot_step, (ref_v, low_v) in snapshots.items():
            rel = (low_v.float() - ref_v).norm() / ref_v.norm().clamp_min(1e-30)
            cos = torch.nn.functional.cosine_similarity(
                low_v.float().reshape(1, -1), ref_v.reshape(1, -1)
            ).item()
            print(
                f"BF16 second-moment trajectory step={snapshot_step}: "
                f"relative_l2={rel.item():.6g}, cosine={cos:.8f}"
            )

        reference_state = reference.state[reference_param]
        compressed_state = compressed.state[compressed_param]
        for name in ("exp_avg", "exp_avg_sq"):
            actual = compressed_state[name].float()
            expected = reference_state[name]
            relative_l2 = (actual - expected).norm() / expected.norm().clamp_min(1e-30)
            cosine = torch.nn.functional.cosine_similarity(
                actual.reshape(1, -1), expected.reshape(1, -1)
            ).item()
            self.assertTrue(torch.isfinite(actual).all())
            print(
                f"BF16 long-run {name}: relative_l2={relative_l2.item():.6g}, "
                f"cosine={cosine:.8f}, "
                f"max_abs={(actual-expected).abs().max().item():.6g}"
            )
            print(
                f"BF16 long-run {name} zeros: "
                f"stored={(compressed_state[name] == 0).sum().item()}, "
                f"reference={(expected == 0).sum().item()}"
            )
            if name == "exp_avg_sq":
                for lower, upper in ((1e-8, 1e-6), (1e-6, 1e-4),
                                     (1e-4, 1e-2), (1e-2, 1.0)):
                    mask = (scales >= lower) & (scales < upper)
                    bucket_actual = actual[mask]
                    bucket_expected = expected[mask]
                    bucket_rel = (
                        (bucket_actual - bucket_expected).norm()
                        / bucket_expected.norm().clamp_min(1e-30)
                    )
                    print(
                        f"BF16 long-run exp_avg_sq scale-bin=[{lower:g},{upper:g}): "
                        f"n={mask.sum().item()}, relative_l2={bucket_rel.item():.6g}, "
                        f"stored_zeros={(compressed_state[name][mask] == 0).sum().item()}"
                    )
        update_ref = reference_param.detach() - initial
        update_compressed = compressed_param.detach() - initial
        update_cosine = torch.nn.functional.cosine_similarity(
            update_ref.reshape(1, -1), update_compressed.reshape(1, -1)
        ).item()
        self.assertTrue(torch.isfinite(compressed_param).all())
        self.assertTrue(torch.isfinite(compressed_state["exp_avg"]).all())
        self.assertTrue(torch.isfinite(compressed_state["exp_avg_sq"]).all())
        print(
            f"BF16 long-run parameters: max_abs="
            f"{(compressed_param-reference_param).abs().max().item():.6g}, "
            f"update_cosine={update_cosine:.8f}"
        )




    def test_bf16_second_moment_error_feedback_precision_probe(self):
        """Compare plain BF16 state with BF16 plus FP16 residual compensation."""
        torch.manual_seed(20261235)
        beta2 = 0.999
        scales = torch.pow(torch.tensor(10.0), torch.linspace(-8.0, 0.0, 512))
        reference = torch.zeros_like(scales)
        plain = torch.zeros_like(scales, dtype=torch.bfloat16)
        compensated = torch.zeros_like(scales, dtype=torch.bfloat16)
        residual = torch.zeros_like(scales, dtype=torch.float16)

        for step in range(5000):
            grad = torch.randn_like(scales) * scales
            if step % 4 != 0:
                grad[step % 4::4] = 0
            if step % 97 == 0:
                grad.mul_(1e-2)

            increment = grad.square().mul(1.0 - beta2)
            reference.mul_(beta2).add_(increment)
            plain_work = plain.float().mul(beta2).add(increment)
            plain.copy_(plain_work)

            # Error feedback retains the portion discarded by BF16 rounding.
            compensated_work = (
                compensated.float() + residual.float()
            ).mul(beta2).add(increment)
            rounded = compensated_work.to(torch.bfloat16)
            residual.copy_((compensated_work - rounded.float()).to(torch.float16))
            compensated.copy_(rounded)

        def report(label, actual):
            difference = actual.float() - reference
            relative_l2 = difference.norm() / reference.norm().clamp_min(1e-30)
            cosine = torch.nn.functional.cosine_similarity(
                actual.float().reshape(1, -1), reference.reshape(1, -1)
            ).item()
            print(
                f"BF16 error-feedback probe {label}: "
                f"relative_l2={relative_l2.item():.6g}, cosine={cosine:.8f}, "
                f"max_abs={difference.abs().max().item():.6g}"
            )
            self.assertTrue(torch.isfinite(actual.float()).all())
            self.assertTrue(torch.isfinite(relative_l2))
            return relative_l2.item()

        plain_error = report("plain", plain)
        compensated_error = report("BF16+FP16 residual", compensated)
        # Screening gates for this fixed synthetic recurrence only: verify
        # compensation materially improves the error without claiming AdamW
        # parameter-trajectory equivalence.
        self.assertLess(compensated_error, plain_error * 0.1)
        self.assertLess(compensated_error, 0.01)
        print(
            "BF16 error-feedback probe persistent bytes/element: "
            f"plain={plain.element_size()}, "
            f"compensated={compensated.element_size()+residual.element_size()}, "
            "FP32_reference=4"
        )
        self.assertEqual(compensated.dtype, torch.bfloat16)
        self.assertEqual(residual.dtype, torch.float16)


    def test_integrated_error_feedback_optimizer_long_run(self):
        torch.manual_seed(20261236)
        initial = torch.randn(512, dtype=torch.float32) * 0.1
        reference_param = torch.nn.Parameter(initial.clone())
        plain_param = torch.nn.Parameter(initial.clone())
        compensated_param = torch.nn.Parameter(initial.clone())
        first_comp_param = torch.nn.Parameter(initial.clone())
        kwargs = dict(
            lr=2e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
        )
        reference = torch.optim.AdamW([reference_param], **kwargs)
        plain = TiledAdamW(
            [plain_param], tile_size=64, state_dtype=torch.bfloat16, **kwargs
        )
        compensated = TiledAdamW(
            [compensated_param], tile_size=64, state_dtype=torch.bfloat16,
            second_moment_error_feedback=True, **kwargs
        )
        first_comp = TiledAdamW(
            [first_comp_param], tile_size=64, state_dtype=torch.bfloat16,
            first_moment_error_feedback=True, **kwargs
        )
        scales = torch.pow(
            torch.tensor(10.0), torch.linspace(-8.0, 0.0, initial.numel())
        )
        for step in range(5000):
            grad = torch.randn_like(initial) * scales
            if step % 4 != 0:
                grad[step % 4::4] = 0
            if step % 97 == 0:
                grad.mul_(1e-2)
            for parameter, optimizer in (
                (reference_param, reference),
                (plain_param, plain),
                (compensated_param, compensated),
                (first_comp_param, first_comp),
            ):
                parameter.grad = grad.clone()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        ref_state = reference.state[reference_param]
        plain_state = plain.state[plain_param]
        comp_state = compensated.state[compensated_param]
        first_comp_state = first_comp.state[first_comp_param]
        for label, state in (("plain", plain_state), ("feedback", comp_state)):
            actual = state["exp_avg_sq"].float()
            if label == "feedback":
                actual = actual + state["exp_avg_sq_residual"].float()
            expected = ref_state["exp_avg_sq"]
            relative_l2 = (actual - expected).norm() / expected.norm().clamp_min(1e-30)
            cosine = torch.nn.functional.cosine_similarity(
                actual.reshape(1, -1), expected.reshape(1, -1)
            ).item()
            print(
                f"Integrated error-feedback {label} exp_avg_sq: "
                f"relative_l2={relative_l2.item():.6g}, cosine={cosine:.8f}"
            )
            self.assertTrue(torch.isfinite(actual).all())
        plain_actual = plain_state["exp_avg_sq"].float()
        comp_actual = (
            comp_state["exp_avg_sq"].float()
            + comp_state["exp_avg_sq_residual"].float()
        )
        plain_error = (
            (plain_actual - ref_state["exp_avg_sq"]).norm()
            / ref_state["exp_avg_sq"].norm().clamp_min(1e-30)
        )
        comp_error = (
            (comp_actual - ref_state["exp_avg_sq"]).norm()
            / ref_state["exp_avg_sq"].norm().clamp_min(1e-30)
        )
        self.assertLess(comp_error.item(), plain_error.item() * 0.1)
        self.assertTrue(torch.isfinite(compensated_param).all())
        self.assertTrue(torch.isfinite(comp_state["exp_avg_sq_residual"]).all())
        first_actual = comp_state["exp_avg"].float()
        first_expected = ref_state["exp_avg"]
        first_comp_reconstructed = (
            first_comp_state["exp_avg"].float()
            + first_comp_state["exp_avg_residual"].float()
        )
        first_comp_relative_l2 = (
            (first_comp_reconstructed - first_expected).norm()
            / first_expected.norm().clamp_min(1e-30)
        )
        print(
            "Integrated first-moment feedback state: "
            f"relative_l2={first_comp_relative_l2.item():.6g}"
        )
        first_relative_l2 = (
            (first_actual - first_expected).norm()
            / first_expected.norm().clamp_min(1e-30)
        )
        first_cosine = torch.nn.functional.cosine_similarity(
            first_actual.reshape(1, -1), first_expected.reshape(1, -1)
        ).item()
        reference_update = reference_param.detach() - initial
        plain_update = plain_param.detach() - initial
        compensated_update = compensated_param.detach() - initial
        first_comp_update = first_comp_param.detach() - initial
        first_comp_update_cosine = torch.nn.functional.cosine_similarity(
            first_comp_update.reshape(1, -1), reference_update.reshape(1, -1)
        ).item()
        plain_update_cosine = torch.nn.functional.cosine_similarity(
            plain_update.reshape(1, -1), reference_update.reshape(1, -1)
        ).item()
        update_cosine = torch.nn.functional.cosine_similarity(
            compensated_update.reshape(1, -1), reference_update.reshape(1, -1)
        ).item()
        print(
            "Integrated error-feedback first moment: "
            f"relative_l2={first_relative_l2.item():.6g}, cosine={first_cosine:.8f}"
        )
        print(
            "Integrated BF16 parameter trajectory: "
            f"max_abs={(plain_param-reference_param).abs().max().item():.6g}, "
            f"update_cosine={plain_update_cosine:.8f}"
        )
        print(
            "Integrated second-moment feedback parameter trajectory: "
            f"max_abs={(compensated_param-reference_param).abs().max().item():.6g}, "
            f"update_cosine={update_cosine:.8f}"
        )
        print(
            "Integrated first-moment feedback parameter trajectory: "
            f"max_abs={(first_comp_param-reference_param).abs().max().item():.6g}, "
            f"update_cosine={first_comp_update_cosine:.8f}, "
            f"vs_plain_max_abs={(first_comp_param-plain_param).abs().max().item():.6g}"
        )

    def test_error_feedback_state_dict_resume_preserves_residual(self):
        torch.manual_seed(20261237)
        initial = torch.randn(31, dtype=torch.float32)
        first_param = torch.nn.Parameter(initial.clone())
        resumed_param = torch.nn.Parameter(initial.clone())
        kwargs = dict(
            lr=5e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
        )
        first = TiledAdamW(
            [first_param], tile_size=7, state_dtype=torch.bfloat16,
            second_moment_error_feedback=True, first_moment_error_feedback=True, **kwargs
        )
        for _ in range(20):
            first_param.grad = torch.randn_like(initial)
            first.step()
            first.zero_grad(set_to_none=True)
        resumed_param.data.copy_(first_param.detach())
        resumed = TiledAdamW(
            [resumed_param], tile_size=5, state_dtype=torch.bfloat16,
            second_moment_error_feedback=True, first_moment_error_feedback=True, **kwargs
        )
        resumed.load_state_dict(first.state_dict())
        self.assertEqual(
            resumed.state[resumed_param]["exp_avg_residual"].dtype,
            torch.float16,
        )
        self.assertEqual(
            resumed.state[resumed_param]["exp_avg_sq_residual"].dtype,
            torch.float16,
        )
        for _ in range(10):
            grad = torch.randn_like(initial)
            first_param.grad = grad.clone()
            resumed_param.grad = grad.clone()
            first.step()
            resumed.step()
            first.zero_grad(set_to_none=True)
            resumed.zero_grad(set_to_none=True)
        self.assertTrue(torch.equal(first_param, resumed_param))
        for key in ("exp_avg", "exp_avg_residual", "exp_avg_sq", "exp_avg_sq_residual"):
            self.assertTrue(torch.equal(
                first.state[first_param][key], resumed.state[resumed_param][key]
            ))


    def test_error_feedback_parameter_trajectory_multiseed_screen(self):
        cosine_results = {"plain": [], "first": [], "second": []}
        deviation_results = {"plain": [], "first": [], "second": []}
        cumulative_displacement_norm_relative_errors = {"plain": [], "first": [], "second": []}
        per_step_norm_relative_errors = {"plain": [], "first": [], "second": []}
        per_step_cosines = {"plain": [], "first": [], "second": []}
        kwargs = dict(
            lr=2e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
        )
        for seed in (1729, 2718, 31415, 42424, 65537):
            torch.manual_seed(seed)
            initial = torch.randn(256, dtype=torch.float32) * 0.1
            parameters = {
                name: torch.nn.Parameter(initial.clone())
                for name in ("reference", "plain", "first", "second")
            }
            optimizers = {
                "reference": torch.optim.AdamW([parameters["reference"]], **kwargs),
                "plain": TiledAdamW(
                    [parameters["plain"]], tile_size=64,
                    state_dtype=torch.bfloat16, **kwargs
                ),
                "first": TiledAdamW(
                    [parameters["first"]], tile_size=64,
                    state_dtype=torch.bfloat16,
                    first_moment_error_feedback=True, **kwargs
                ),
                "second": TiledAdamW(
                    [parameters["second"]], tile_size=64,
                    state_dtype=torch.bfloat16,
                    second_moment_error_feedback=True, **kwargs
                ),
            }
            scales = torch.pow(
                torch.tensor(10.0), torch.linspace(-8.0, 0.0, initial.numel())
            )
            for step in range(2000):
                grad = torch.randn_like(initial) * scales
                if step % 4 != 0:
                    grad[step % 4::4] = 0
                if step % 97 == 0:
                    grad.mul_(1e-2)
                before = {
                    name: parameter.detach().clone()
                    for name, parameter in parameters.items()
                }
                for name, optimizer in optimizers.items():
                    parameters[name].grad = grad.clone()
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                reference_step_update = (
                    parameters["reference"].detach() - before["reference"]
                )
                reference_step_norm = reference_step_update.norm().clamp_min(1e-30)
                for name in ("plain", "first", "second"):
                    step_update = parameters[name].detach() - before[name]
                    per_step_norm_relative_errors[name].append(
                        ((step_update.norm() - reference_step_norm).abs()
                         / reference_step_norm).item()
                    )
                    per_step_cosines[name].append(
                        torch.nn.functional.cosine_similarity(
                            step_update.reshape(1, -1),
                            reference_step_update.reshape(1, -1),
                        ).item()
                    )

            reference_update = parameters["reference"].detach() - initial
            for name in ("plain", "first", "second"):
                update = parameters[name].detach() - initial
                cosine = torch.nn.functional.cosine_similarity(
                    update.reshape(1, -1), reference_update.reshape(1, -1)
                ).item()
                deviation = (
                    parameters[name].detach() - parameters["reference"].detach()
                ).abs().max().item()
                reference_norm = reference_update.norm().clamp_min(1e-30)
                norm_relative_error = (
                    (update.norm() - reference_norm).abs() / reference_norm
                ).item()
                cosine_results[name].append(cosine)
                deviation_results[name].append(deviation)
                cumulative_displacement_norm_relative_errors[name].append(norm_relative_error)
                self.assertTrue(torch.isfinite(parameters[name]).all())
            print(
                f"Error-feedback multiseed seed={seed}: "
                + ", ".join(
                    f"{name}_cos={cosine_results[name][-1]:.8f}"
                    for name in ("plain", "first", "second")
                )
            )

        for name in ("plain", "first", "second"):
            values = torch.tensor(cosine_results[name])
            deviations = torch.tensor(deviation_results[name])
            norm_errors = torch.tensor(cumulative_displacement_norm_relative_errors[name])
            print(
                f"Error-feedback multiseed summary {name}: "
                f"mean_cos={values.mean().item():.8f}, "
                f"min_cos={values.min().item():.8f}, "
                f"mean_max_abs={deviations.mean().item():.6g}, "
                f"mean_cumulative_displacement_norm_rel_error={norm_errors.mean().item():.6g}, "
                f"max_cumulative_displacement_norm_rel_error={norm_errors.max().item():.6g}, "
                f"mean_per_step_norm_rel_error={torch.tensor(per_step_norm_relative_errors[name]).mean().item():.6g}, "
                f"max_per_step_norm_rel_error={torch.tensor(per_step_norm_relative_errors[name]).max().item():.6g}, "
                f"mean_per_step_cos={torch.tensor(per_step_cosines[name]).mean().item():.8f}, "
                f"min_per_step_cos={torch.tensor(per_step_cosines[name]).min().item():.8f}"
            )


if __name__ == "__main__":
    unittest.main()
