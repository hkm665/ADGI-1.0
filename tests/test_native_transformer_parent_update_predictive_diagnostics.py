import unittest

import torch

from scripts.native_transformer_parent_update_predictive_diagnostics import (
    attach_validation_effect,
    gradient_update_geometry,
    per_example_validation_metrics,
    virtual_optimizer_update_geometry,
)


class PerExampleValidationDiagnosticsTests(unittest.TestCase):
    def test_per_example_loss_accuracy_and_margin(self):
        logits = torch.tensor([[[0.0, 3.0, 1.0], [0.0, 0.0, 0.0]], [[4.0, 1.0, 0.0], [0.0, 0.0, 0.0]]])
        labels = torch.tensor([[0, 1], [0, 1]])
        result = per_example_validation_metrics(logits, labels)
        self.assertEqual(result["per_example_accuracy"], [1.0, 0.0])
        self.assertGreater(result["per_example_margin"][0], 0.0)
        self.assertLess(result["per_example_margin"][1], 0.0)
        self.assertGreater(result["per_example_loss"][1], result["per_example_loss"][0])

    def test_every_example_must_have_a_target(self):
        logits = torch.zeros((2, 1, 3))
        labels = torch.tensor([[0, -100], [0, 1]])
        with self.assertRaises(ValueError):
            per_example_validation_metrics(logits, labels)

    def test_skip_step_has_zero_per_example_effect(self):
        before = {
            "aggregate": {"loss": 1.0, "accuracy": 0.5},
            "per_example_loss": [1.0, 2.0],
            "per_example_accuracy": [1.0, 0.0],
            "per_example_margin": [0.2, -0.3],
        }
        after = {
            "aggregate": {"loss": 1.0, "accuracy": 0.5},
            "per_example_loss": [1.0, 2.0],
            "per_example_accuracy": [1.0, 0.0],
            "per_example_margin": [0.2, -0.3],
        }
        step = attach_validation_effect({"update": 254, "skipped": True}, before, after)
        self.assertEqual(step["per_example_loss_before"], [1.0, 2.0])
        self.assertEqual(step["per_example_accuracy_before"], [1.0, 0.0])
        self.assertEqual(step["per_example_margin_before"], [0.2, -0.3])
        self.assertEqual(step["per_example_loss_after"], [1.0, 2.0])
        self.assertEqual(step["per_example_accuracy_after"], [1.0, 0.0])
        self.assertEqual(step["per_example_margin_after"], [0.2, -0.3])
        self.assertEqual(step["per_example_loss_delta"], [0.0, 0.0])
        self.assertEqual(step["per_example_accuracy_delta"], [0.0, 0.0])
        self.assertEqual(step["per_example_margin_delta"], [0.0, 0.0])

    def test_gradient_alignment_and_first_order_update_projection(self):
        train = [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 2.0])]
        validation = [torch.tensor([0.0, 3.0]), torch.tensor([0.0, 1.0])]
        deltas = [torch.tensor([0.0, -0.1]), torch.tensor([0.0, -0.2])]
        result = gradient_update_geometry(train, validation, deltas)
        self.assertAlmostEqual(result["train_validation_gradient_dot"], 2.0)
        self.assertGreater(result["train_validation_gradient_cosine"], 0.0)
        self.assertAlmostEqual(result["first_order_predicted_validation_loss_delta"], -0.5)

    def test_virtual_adamw_preview_matches_live_optimizer_without_mutation(self):
        torch.manual_seed(17)
        model = torch.nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.01, weight_decay=0.0, foreach=False, fused=False
        )
        warmup = model(torch.ones(4, 3)).pow(2).mean()
        warmup.backward()
        optimizer.step()
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer.zero_grad(set_to_none=True)
        train_loss = model(torch.tensor([[0.2, -0.3, 0.7], [0.1, 0.4, -0.2]])).pow(2).mean()
        train_gradients = torch.autograd.grad(train_loss, parameters)
        validation_loss = model(torch.tensor([[0.5, 0.1, -0.4], [-0.2, 0.6, 0.3]])).pow(2).mean()
        validation_gradients = torch.autograd.grad(validation_loss, parameters)
        for parameter, gradient in zip(parameters, train_gradients):
            parameter.grad = gradient.detach().clone()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)

        model_before = [parameter.detach().clone() for parameter in parameters]
        geometry, predicted_deltas = virtual_optimizer_update_geometry(
            model, optimizer, parameters, validation_gradients
        )
        for parameter, before in zip(parameters, model_before):
            torch.testing.assert_close(parameter.detach(), before)

        optimizer.step()
        actual_deltas = [
            parameter.detach() - before for parameter, before in zip(parameters, model_before)
        ]
        for actual, predicted in zip(actual_deltas, predicted_deltas):
            torch.testing.assert_close(actual, predicted, rtol=1e-6, atol=1e-8)
        self.assertIn("virtual_first_order_predicted_validation_loss_delta", geometry)
        self.assertGreater(geometry["virtual_parameter_update_l2"], 0.0)

    def test_opposed_gradients_have_negative_alignment(self):
        result = gradient_update_geometry([torch.tensor([1.0, 0.0])], [torch.tensor([-2.0, 0.0])])
        self.assertAlmostEqual(result["train_validation_gradient_cosine"], -1.0)
        self.assertLess(result["train_validation_gradient_dot"], 0.0)


if __name__ == "__main__":
    unittest.main()
