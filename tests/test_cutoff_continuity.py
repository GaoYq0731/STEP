import unittest

import torch
from e3nn import o3
from torch import nn

from step.model_for_hub import STEPLayer


class CutoffContinuityTest(unittest.TestCase):
    def test_tensor_product_weights_vanish_at_cutoff_after_biased_projection(self) -> None:
        cutoff = 5.0
        layer = STEPLayer(
            irreps_in=o3.Irreps("1x0e"),
            irreps_out=o3.Irreps("1x0e"),
            edge_irreps=o3.Irreps("1x0e"),
            cutoff=cutoff,
            cutoff_polynomial_order=6,
            avg_num_neighbors=1.0,
            num_radial_basis=2,
            radial_hidden_dims=(3,),
            message_irreps_mode="same",
        ).double()

        with torch.no_grad():
            for module in layer.radial_mlp.modules():
                if isinstance(module, nn.Linear):
                    module.weight.zero_()
                    module.bias.fill_(0.5)
            layer.tp_weight_proj.weight.zero_()
            layer.tp_weight_proj.bias.fill_(1.0)

        captured_weights = []

        def capture_weights(_module, inputs) -> None:
            captured_weights.append(inputs[2])

        handle = layer.tensor_product.register_forward_pre_hook(capture_weights)
        try:
            node_features = torch.ones((2, 1), dtype=torch.float64)
            edge_index = torch.tensor([[0], [1]], dtype=torch.long)
            edge_harmonics = torch.ones((1, 1), dtype=torch.float64)

            inside = torch.tensor([[0.5 * cutoff]], dtype=torch.float64)
            layer(node_features, edge_index, inside, edge_harmonics)
            self.assertGreater(captured_weights[-1].abs().max().item(), 0.0)

            boundary = torch.tensor([[cutoff]], dtype=torch.float64, requires_grad=True)
            layer(node_features, edge_index, boundary, edge_harmonics)
            boundary_weights = captured_weights[-1]
            self.assertTrue(torch.equal(boundary_weights, torch.zeros_like(boundary_weights)))

            boundary_gradient = torch.autograd.grad(boundary_weights.sum(), boundary)[0]
            self.assertTrue(torch.equal(boundary_gradient, torch.zeros_like(boundary_gradient)))
        finally:
            handle.remove()


if __name__ == "__main__":
    unittest.main()
