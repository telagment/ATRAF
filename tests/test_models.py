import unittest

import torch

from atraf.models import (
    MultiHeadAttention,
    create_fnet_hybrid,
    make_autoencoder_model,
    make_transformer_model,
)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(42)

    def test_autoencoder_eval_and_signed_output(self):
        model = make_autoencoder_model(16, 8, 2, dropout=0.5).eval()
        x = torch.randn(4, 16, 2)
        with torch.no_grad():
            z = model.encoder(x)
            self.assertEqual(z.shape, (4, 8, 2))
            self.assertTrue((z >= 0).all())
            torch.testing.assert_close(z, model.encoder(x), rtol=0, atol=0)
            model.decoder.linears[-1].weight.zero_()
            model.decoder.linears[-1].bias.fill_(-1)
            torch.testing.assert_close(model(x), -torch.ones_like(x))

    def test_univariate_projection(self):
        for width in (2, 3):
            with self.subTest(width=width):
                model = make_autoencoder_model(16, 8, 1)
                reconstructor = create_fnet_hybrid(2, width, 8, channels=1)
                x = torch.randn(4, 16, 1)
                self.assertEqual(reconstructor(model.encoder(x)).shape, (4, 8, 1))
                self.assertEqual(model(x).shape, x.shape)
                self.assertTrue(all(p.numel() > 0 for p in model.parameters()))

    def test_visible_keys_and_eval_dropout(self):
        attn = MultiHeadAttention(2, 4, dropout=0.8).eval()
        with torch.no_grad():
            for layer in attn.linears:
                layer.weight.copy_(torch.eye(4))
                layer.bias.zero_()
            x = torch.randn(3, 5, 4)
            mask = torch.tensor([True, False, False, False, False])[None, None, None, :]
            # With exactly one visible key, all queries must reproduce its value.
            torch.testing.assert_close(attn(x, mask), x[:, :1].expand_as(x))

    def test_reconstructors_with_odd_width(self):
        for factory in (make_transformer_model, create_fnet_hybrid):
            with self.subTest(factory=factory.__name__):
                model = factory(2, 3, 7, dropout=0.4)
                mask = torch.ones(1, 1, 7, 7, dtype=torch.bool)
                mask[..., 2:5] = False
                x = torch.randn(3, 7, 3)
                x[:, 2:5] = 0
                output = model(x, src_mask=mask)
                self.assertEqual(output.shape, x.shape)
                output.square().mean().backward()
                for param in model.parameters():
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())
                model.eval()
                with torch.no_grad():
                    first = model(x, mask)
                    torch.testing.assert_close(first, model(x, mask), rtol=0, atol=0)
                    torch.testing.assert_close(first[:1], model(x[:1], mask))

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            make_autoencoder_model(8, 8, 2)
        with self.assertRaises(ValueError):
            make_transformer_model(1, 3, 8, h=2)
        with self.assertRaises(ValueError):
            create_fnet_hybrid(0, 3, 8)
        with self.assertRaises(ValueError):
            create_fnet_hybrid(1, 3, 8)
        with self.assertRaises(ValueError):
            make_transformer_model(1, 3, 8, channels=0)
