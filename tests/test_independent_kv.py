"""CPU checks for the E6 routing control, up to the scan inputs."""

import unittest

import torch
from torch import nn

from cop_mamba.models.cross_modal import CoupledMamba3Fork


def capture_scan_inputs(fork):
    captured = {}
    for target, cell in fork.cells.items():
        # Inspect the mixtures before normalization and avoid CUDA kernels.
        cell.B_norm = nn.Identity()
        cell.C_norm = nn.Identity()

        def capture(*, K, V, name=target, **kwargs):
            captured[name] = (K, V)
            return V

        cell.scan = capture
    return captured


class IndependentKVTests(unittest.TestCase):
    def test_initialization_and_checkpoint_keys(self):
        options = dict(d_model=128, d_state=64, headdim=32, use_gcmn_gate=True)
        torch.manual_seed(42)
        shared = CoupledMamba3Fork(**options)
        state = torch.get_rng_state()
        torch.manual_seed(42)
        split = CoupledMamba3Fork(**options, independent_kv=True)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        base, extra = shared.state_dict(), split.state_dict()
        self.assertFalse(any(k.startswith("value_heads.") for k in base))
        self.assertEqual(extra.keys() - base.keys(), {
            f"value_heads.{target}.{key}"
            for target in split.modalities for key in ("weight", "bias")
        })
        for key in base:
            self.assertTrue(torch.equal(base[key], extra[key]), key)
        self.assertEqual(sum(p.numel() for p in split.value_heads.parameters()), 774)
        capture_scan_inputs(shared)
        capture_scan_inputs(split)
        inputs = [torch.randn(2, 3, 128) for _ in range(3)]
        for a, b in zip(shared(*inputs), split(*inputs)):
            self.assertTrue(torch.equal(a, b))

    def test_value_head_changes_only_values(self):
        torch.manual_seed(42)
        fork = CoupledMamba3Fork(d_model=16, d_state=8, headdim=8, independent_kv=True)
        captured = capture_scan_inputs(fork)
        inputs = [torch.randn(2, 3, 16) for _ in range(3)]
        fork(*inputs)
        key, value = captured["audio"]
        head = fork.value_heads["audio"]
        with torch.no_grad():
            head.weight.zero_()
            head.bias.copy_(torch.tensor([3.0, -3.0]))
        fork(*inputs)
        new_key, new_value = captured["audio"]
        self.assertTrue(torch.equal(key, new_key))
        self.assertFalse(torch.equal(value, new_value))
        cell = fork.cells["audio"]
        a, b = head.bias.softmax(-1)
        expected = a * cell.v_projs["visual"](inputs[1]) + b * cell.v_projs["lexical"](inputs[2])
        torch.testing.assert_close(new_value.flatten(2), expected)
        new_value.sum().backward()
        self.assertIsNone(fork.weight_nets["audio"][-1].weight.grad)
        self.assertGreater(head.weight.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
