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


if __name__ == "__main__":
    unittest.main()
