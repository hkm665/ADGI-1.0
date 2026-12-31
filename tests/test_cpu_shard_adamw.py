import tempfile
import unittest

import torch

from adgi.cpu_shard_adamw import CPUShardAdamW
from adgi.disk_generation_store import DiskTensorGenerationStore


class CPUShardAdamWTests(unittest.TestCase):
    def _make_pair(self, tile_size):
        torch.manual_seed(20261231)
        initial_a = torch.randn(3, 5)
        initial_b = torch.randn(8)
        ref_a, ref_b = torch.nn.Parameter(initial_a.clone()), torch.nn.Parameter(initial_b.clone())
        got_a, got_b = torch.nn.Parameter(initial_a.clone()), torch.nn.Parameter(initial_b.clone())
        kwargs = dict(lr=7e-4, betas=(0.87, 0.995), eps=1e-8, weight_decay=0.021)
        reference = torch.optim.AdamW([ref_a, ref_b], **kwargs, foreach=False, fused=False)
        actual = CPUShardAdamW([ref for ref in (got_a, got_b)], tile_size=tile_size, **kwargs)
        return (ref_a, ref_b), (got_a, got_b), reference, actual

    def test_matches_adamw_after_each_step_across_uneven_tiles(self):
        for tile_size in (1, 4, 7, 64):
            refs, actuals, reference, actual = self._make_pair(tile_size)
            torch.manual_seed(42)
            for step in range(6):
                grads = [torch.randn_like(p) for p in refs]
                if step == 2:
                    grads[0].mul_(0.1)
                for p, g in zip(refs, grads):
                    p.grad = g.clone()
                for p, g in zip(actuals, grads):
                    p.grad = g.clone()
                reference.step()
                actual.step()
                for rp, ap in zip(refs, actuals):
                    self.assertTrue(torch.allclose(rp, ap, atol=2e-6, rtol=2e-6))
                for p_ref, p_actual in zip(refs, actuals):
                    key = actual._keys[p_actual]
                    for suffix, state_name in ((".exp_avg", "exp_avg"), (".exp_avg_sq", "exp_avg_sq")):
                        flat_expected = reference.state[p_ref][state_name].reshape(-1)
                        flat_actual_numel = p_actual.numel()
                        flat_actual = torch.cat([
                            actual.store.read_tile(key + suffix, start, min(start + tile_size, flat_actual_numel))
                            for start in range(0, flat_actual_numel, tile_size)
                        ])
                        self.assertTrue(torch.allclose(flat_expected, flat_actual, atol=2e-6, rtol=2e-6))

    def test_resume_matches_uninterrupted_trajectory(self):
        refs, actuals, reference, actual = self._make_pair(4)
        torch.manual_seed(7)
        grads = [[torch.randn_like(p) for p in refs] for _ in range(6)]
        for batch in grads[:3]:
            for p, g in zip(refs, batch):
                p.grad = g.clone()
            for p, g in zip(actuals, batch):
                p.grad = g.clone()
            reference.step()
            actual.step()

        resumed_params = [torch.nn.Parameter(p.detach().clone()) for p in actuals]
        resumed = CPUShardAdamW(resumed_params, tile_size=2, lr=7e-4,
                                betas=(0.87, 0.995), eps=1e-8, weight_decay=0.021)
        resumed.load_state_dict(actual.state_dict())
        self.assertEqual(resumed.store.tile_size, 4)

        for batch in grads[3:]:
            for p, g in zip(refs, batch):
                p.grad = g.clone()
            for p, g in zip(resumed_params, batch):
                p.grad = g.clone()
            reference.step()
            resumed.step()
        for rp, ap in zip(refs, resumed_params):
            self.assertTrue(torch.allclose(rp, ap, atol=2e-6, rtol=2e-6))


    def test_tile_stream_checkpoint_resume_matches_uninterrupted_trajectory(self):
        torch.manual_seed(20261231)
        initial = [torch.randn(3, 5), torch.randn(7)]
        ref_params = [torch.nn.Parameter(x.clone()) for x in initial]
        train_params = [torch.nn.Parameter(x.clone()) for x in initial]
        kwargs = dict(lr=7e-4, betas=(0.87, 0.995), eps=1e-8, weight_decay=0.021)
        reference = torch.optim.AdamW(ref_params, **kwargs, foreach=False, fused=False)
        uninterrupted = CPUShardAdamW(train_params, tile_size=4, **kwargs)
        torch.manual_seed(77)
        batches = [[torch.randn_like(p) for p in ref_params] for _ in range(7)]

        for batch in batches[:3]:
            for p, g in zip(ref_params, batch):
                p.grad = g.clone()
            for p, g in zip(train_params, batch):
                p.grad = g.clone()
            reference.step()
            uninterrupted.step()

        metadata = uninterrupted.shard_checkpoint_metadata()
        streamed_records = list(uninterrupted.iter_shard_checkpoint_tiles())
        self.assertLessEqual(max(r["tensor"].numel() for r in streamed_records), 4)

        resumed_params = [torch.nn.Parameter(p.detach().clone()) for p in train_params]
        resumed = CPUShardAdamW(resumed_params, tile_size=2, **kwargs)
        resumed.restore_shard_checkpoint_tiles(metadata, iter(streamed_records))
        self.assertEqual(resumed.store.tile_size, 4)

        for batch in batches[3:]:
            for p, g in zip(ref_params, batch):
                p.grad = g.clone()
            for p, g in zip(resumed_params, batch):
                p.grad = g.clone()
            reference.step()
            resumed.step()

        for expected, actual in zip(ref_params, resumed_params):
            self.assertTrue(torch.allclose(expected, actual, atol=2e-6, rtol=2e-6))
        self.assertEqual(resumed.shard_checkpoint_metadata()["steps"], [7, 7])

    def test_tile_stream_restore_rejects_bad_metadata_without_live_mutation(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))
        optimizer = CPUShardAdamW([parameter], tile_size=2, lr=4e-4)
        parameter.grad = torch.tensor([0.2, -0.1, 0.3])
        optimizer.step()
        before_parameter = parameter.detach().clone()
        before_metadata = optimizer.shard_checkpoint_metadata()
        before_tiles = list(optimizer.iter_shard_checkpoint_tiles())

        malformed = dict(before_metadata)
        malformed["parameters"] = [{"key": "wrong", "shape": [3], "dtype": "torch.float32"}]
        with self.assertRaisesRegex(ValueError, "identity manifest"):
            optimizer.restore_shard_checkpoint_tiles(malformed, iter(before_tiles))
        self.assertTrue(torch.equal(parameter, before_parameter))
        self.assertEqual(optimizer.shard_checkpoint_metadata(), before_metadata)
        after_tiles = list(optimizer.iter_shard_checkpoint_tiles())
        for before, after in zip(before_tiles, after_tiles):
            self.assertTrue(torch.equal(before["tensor"], after["tensor"]))
            self.assertEqual(before["sha256"], after["sha256"])


    def test_disk_generation_checkpoint_resume_matches_uninterrupted_trajectory(self):
        torch.manual_seed(20261231)
        initial = [torch.randn(3, 5), torch.randn(7)]
        ref_params = [torch.nn.Parameter(x.clone()) for x in initial]
        live_params = [torch.nn.Parameter(x.clone()) for x in initial]
        kwargs = dict(lr=7e-4, betas=(0.87, 0.995), eps=1e-8, weight_decay=0.021)
        reference = torch.optim.AdamW(ref_params, **kwargs, foreach=False, fused=False)
        live = CPUShardAdamW(live_params, tile_size=4, parameter_names=["layer.weight", "layer.bias"], **kwargs)
        batches = [[torch.randn_like(p) for p in ref_params] for _ in range(7)]

        for batch in batches[:3]:
            for p, g in zip(ref_params, batch):
                p.grad = g.clone()
            for p, g in zip(live_params, batch):
                p.grad = g.clone()
            reference.step()
            live.step()

        with tempfile.TemporaryDirectory() as directory:
            disk = DiskTensorGenerationStore(directory, tile_numel=4)
            generation = live.publish_shard_checkpoint(disk, expected_parent=None)
            self.assertEqual(generation, 0)

            resumed_params = [torch.nn.Parameter(p.detach().clone()) for p in live_params]
            resumed = CPUShardAdamW(resumed_params, tile_size=4, parameter_names=["layer.weight", "layer.bias"], **kwargs)
            loaded_generation, loaded_step = resumed.restore_shard_checkpoint(disk)
            self.assertEqual((loaded_generation, loaded_step), (0, 3))

            for batch in batches[3:]:
                for p, g in zip(ref_params, batch):
                    p.grad = g.clone()
                for p, g in zip(resumed_params, batch):
                    p.grad = g.clone()
                reference.step()
                resumed.step()

            for expected, actual in zip(ref_params, resumed_params):
                self.assertTrue(torch.allclose(expected, actual, atol=2e-6, rtol=2e-6))
            self.assertEqual(resumed.shard_checkpoint_metadata()["steps"], [7, 7])

    def test_disk_restore_corruption_does_not_mutate_live_optimizer(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        source = CPUShardAdamW([parameter], tile_size=2, parameter_names=["embedding.weight"])
        parameter.grad = torch.tensor([0.1, -0.2, 0.3, -0.4])
        source.step()
        with tempfile.TemporaryDirectory() as directory:
            disk = DiskTensorGenerationStore(directory, tile_numel=2)
            source.publish_shard_checkpoint(disk, expected_parent=None)
            current = disk._read_current()
            generation_dir = disk.generations / f"gen-{current[0]:020d}"
            shard = generation_dir / "parameter_0.exp_avg.00000000.pt"
            shard.write_bytes(shard.read_bytes() + b"corruption")

            target_parameter = torch.nn.Parameter(torch.tensor([8.0, 9.0, 10.0, 11.0]))
            target = CPUShardAdamW([target_parameter], tile_size=2, parameter_names=["embedding.weight"])
            target_before = target_parameter.detach().clone()
            before_metadata = target.shard_checkpoint_metadata()
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                target.restore_shard_checkpoint(disk)
            self.assertTrue(torch.equal(target_parameter, target_before))
            self.assertEqual(target.shard_checkpoint_metadata(), before_metadata)


    def test_disk_checkpoint_rejects_reordered_named_parameters(self):
        left = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        right = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
        source = CPUShardAdamW([left, right], tile_size=2,
                               parameter_names=["encoder.left", "encoder.right"])
        left.grad = torch.tensor([0.1, 0.2])
        right.grad = torch.tensor([-0.1, 0.3])
        source.step()
        with tempfile.TemporaryDirectory() as directory:
            disk = DiskTensorGenerationStore(directory, tile_numel=2)
            source.publish_shard_checkpoint(disk, expected_parent=None)

            target_left = torch.nn.Parameter(left.detach().clone())
            target_right = torch.nn.Parameter(right.detach().clone())
            target = CPUShardAdamW([target_right, target_left], tile_size=2,
                                   parameter_names=["encoder.right", "encoder.left"])
            before = target.shard_checkpoint_metadata()
            with self.assertRaisesRegex(ValueError, "identity manifest"):
                target.restore_shard_checkpoint(disk)
            self.assertEqual(target.shard_checkpoint_metadata(), before)


    def test_disk_checkpoint_requires_explicit_stable_parameter_names(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        optimizer = CPUShardAdamW([parameter], tile_size=2)
        parameter.grad = torch.tensor([0.1, -0.2])
        optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            disk = DiskTensorGenerationStore(directory, tile_numel=2)
            with self.assertRaisesRegex(ValueError, "explicit stable parameter_names"):
                optimizer.publish_shard_checkpoint(disk, expected_parent=None)
            self.assertFalse((disk.root / "CURRENT").exists())

    def test_parameters_without_grad_keep_no_shard_state(self):
        p1 = torch.nn.Parameter(torch.ones(3))
        p2 = torch.nn.Parameter(torch.ones(2))
        opt = CPUShardAdamW([p1, p2], tile_size=2)
        p1.grad = torch.ones_like(p1)
        opt.step()
        self.assertEqual(opt._steps.get(p2, 0), 0)
        self.assertNotIn(p2, opt._keys)
        self.assertEqual(len(opt.store._entries), 2)

    def test_rejects_non_cpu_and_low_precision_parameters(self):
        p = torch.nn.Parameter(torch.ones(3, dtype=torch.float64))
        opt = CPUShardAdamW([p])
        p.grad = torch.ones_like(p)
        with self.assertRaisesRegex(TypeError, "FP32"):
            opt.step()


    def test_invalid_checkpoint_is_rejected_before_live_state_mutation(self):
        source_param = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        source = CPUShardAdamW([source_param], tile_size=2, lr=3e-4)
        source_param.grad = torch.tensor([0.5, -0.25])
        source.step()
        malformed = source.state_dict()
        malformed["cpu_shard_steps"] = [True]

        target_param = torch.nn.Parameter(torch.tensor([4.0, 5.0]))
        target = CPUShardAdamW([target_param], tile_size=3, lr=9e-4)
        target_param.grad = torch.tensor([0.1, 0.2])
        target.step()
        before_parameter = target_param.detach().clone()
        before_store = target.store.state_dict()
        before_lr = target.param_groups[0]["lr"]
        before_steps = dict(target._steps)

        with self.assertRaisesRegex(ValueError, "non-negative integers"):
            target.load_state_dict(malformed)

        self.assertTrue(torch.equal(target_param, before_parameter))
        self.assertEqual(target.store.state_dict()["tile_size"], before_store["tile_size"])
        self.assertEqual(target.store.state_dict()["entries"].keys(), before_store["entries"].keys())
        self.assertEqual(target.param_groups[0]["lr"], before_lr)
        self.assertEqual(target._steps, before_steps)


    def test_mid_computation_failure_leaves_parameters_and_moments_unchanged(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0, 3.0, -4.0]))
        optimizer = CPUShardAdamW([parameter], tile_size=2, lr=5e-4)
        parameter.grad = torch.tensor([0.2, -0.1, 0.3, -0.4])
        optimizer.step()

        before_parameter = parameter.detach().clone()
        before_steps = dict(optimizer._steps)
        before_store = optimizer.store.state_dict()
        parameter.grad = torch.tensor([-0.7, 0.6, -0.5, 0.4])
        original_read = optimizer.store.read_tile
        calls = {"count": 0}

        def fail_during_second_tile(key, start, end, *, device=None):
            calls["count"] += 1
            if calls["count"] == 3:
                raise RuntimeError("injected mid-step shard read failure")
            return original_read(key, start, end, device=device)

        optimizer.store.read_tile = fail_during_second_tile
        with self.assertRaisesRegex(RuntimeError, "injected mid-step"):
            optimizer.step()
        optimizer.store.read_tile = original_read

        self.assertTrue(torch.equal(parameter, before_parameter))
        self.assertEqual(optimizer._steps, before_steps)
        after_store = optimizer.store.state_dict()
        self.assertEqual(after_store["entries"].keys(), before_store["entries"].keys())
        for key in before_store["entries"]:
            for before, after in zip(before_store["entries"][key]["shards"],
                                     after_store["entries"][key]["shards"]):
                self.assertTrue(torch.equal(before["tensor"], after["tensor"]))
                self.assertEqual(before["sha256"], after["sha256"])


if __name__ == "__main__":
    unittest.main()
