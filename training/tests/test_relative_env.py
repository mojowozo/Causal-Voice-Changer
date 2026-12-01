import unittest

import torch

from causalvc.decoder.model import ENV_DIMS, Decoder, envelope, relative_env, settled_env_state


class RelativeEnvelopeTest(unittest.TestCase):
    def test_shape_and_a_static_colour_cancels(self):
        torch.manual_seed(0)
        x = 0.1 * torch.randn(1, 48000)
        e = envelope(x)
        self.assertEqual(tuple(e.shape), (1, 100, ENV_DIMS))
        f0, loud = torch.full((100,), 200.0), torch.full((100,), -30.0)
        rel = relative_env(e[0], f0, loud, settled_env_state(e[0][None], f0[None], loud[None])[0])[0]
        shifted = relative_env(e[0] + torch.arange(ENV_DIMS).float(), f0, loud,
                               settled_env_state((e[0] + torch.arange(ENV_DIMS).float())[None], f0[None], loud[None])[0])[0]
        torch.testing.assert_close(rel, shifted, atol=1e-4, rtol=0)

    def test_streamed_in_blocks_gives_the_whole_sequence(self):
        torch.manual_seed(1)
        e = torch.randn(50, ENV_DIMS)
        f0 = torch.where(torch.rand(50) > 0.3, torch.tensor(150.0), torch.tensor(0.0))
        loud = torch.full((50,), -30.0)
        whole, st_whole = relative_env(e, f0, loud)
        parts, st = [], None
        for a in range(0, 50, 7):
            r, st = relative_env(e[a:a + 7], f0[a:a + 7], loud[a:a + 7], st)
            parts.append(r)
        torch.testing.assert_close(torch.cat(parts), whole)
        torch.testing.assert_close(st, st_whole)

    def test_new_input_starts_as_a_no_op(self):
        torch.manual_seed(2)
        plain, withenv = Decoder(2, content_dim=16, dim=32, blocks=2), Decoder(2, content_dim=16, dim=32, blocks=2, rel_env=ENV_DIMS)
        withenv.load_state_dict(plain.state_dict(), strict=False)
        c, f0, loud, spk = torch.randn(1, 10, 16), torch.full((1, 20), 150.0), torch.full((1, 20), -30.0), torch.tensor([0])
        a, _ = plain.features(c, f0, loud, spk)
        b, _ = withenv.features(c, f0, loud, spk, env=torch.randn(1, 20, ENV_DIMS))
        torch.testing.assert_close(a, b)


if __name__ == "__main__":
    unittest.main()
