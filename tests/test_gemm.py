import unittest

import torch
import torch.nn.functional as F

from sinian_ops import is_ppu_headers_available, verify_12bit_accuracy
from sinian_ops.gemm import (
    PackedBF16_12Bit,
    gemm_bf16_w12bit,
    max_dense_batch,
    pack_dense,
    supports_dense_shape,
    unpack_dense,
)


def _has_ppu_sm89() -> bool:
    if not torch.cuda.is_available() or not is_ppu_headers_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return (major * 10 + minor) >= 89


class TestSinianOpsDenseContract(unittest.TestCase):
    def test_shape_and_batch_contracts(self):
        self.assertTrue(supports_dense_shape(12288, 4096))
        self.assertTrue(supports_dense_shape(4096, 12288))
        self.assertTrue(supports_dense_shape(12352, 2048))
        self.assertTrue(supports_dense_shape(6176, 2048))
        self.assertTrue(supports_dense_shape(248320, 2048))
        self.assertFalse(supports_dense_shape(5120, 18944))
        self.assertFalse(supports_dense_shape(4096, 3456))
        self.assertEqual(max_dense_batch(248320, 2048), 64)
        self.assertEqual(max_dense_batch(12288, 4096), 32)
        self.assertEqual(max_dense_batch(12288, 4096, has_bias=True), 16)
        self.assertEqual(max_dense_batch(6176, 2048), 16)


@unittest.skipUnless(_has_ppu_sm89(), "Requires PPU SM89+ with deep_gemm headers")
class TestSinianOpsDensePPU(unittest.TestCase):
    def test_pack_unpack_and_accuracy_gate(self):
        torch.manual_seed(0)
        w_ok = torch.randn((256, 256), dtype=torch.bfloat16, device="cuda") * 0.02
        w_ok[:, ::17] = 0.0
        self.assertTrue(verify_12bit_accuracy(w_ok))

        w_bad = torch.randn((256, 256), dtype=torch.bfloat16, device="cuda") * 0.05
        w_bad[:, 0] = 64.0
        self.assertFalse(verify_12bit_accuracy(w_bad))
        self.assertIsNone(pack_dense(w_bad, allow_small_shape=True))

        packed = pack_dense(w_ok, allow_small_shape=True)
        self.assertIsInstance(packed, PackedBF16_12Bit)
        unpacked = unpack_dense(packed)
        self.assertTrue(torch.equal(unpacked[:, ::17], torch.zeros_like(w_ok[:, ::17])))
        rel_l2 = (
            (unpacked.float() - w_ok.float()).norm()
            / w_ok.float().norm().clamp_min(1e-8)
        ).item()
        self.assertLess(rel_l2, 1e-4)

    def test_dense_gemm_shapes_bias_k128_and_cuda_graph(self):
        torch.manual_seed(42)
        shapes = [
            (1, 12288, 4096),
            (16, 12288, 4096),
            (4, 4096, 12288),
            (32, 4096, 12288),
            (1, 12352, 2048),
            (16, 6176, 2048),
            (16, 32768, 4096),
            (64, 32768, 4096),
        ]
        for m, n, k in shapes:
            x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * 0.5
            w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02
            packed = pack_dense(w)
            self.assertIsNotNone(packed, f"shape={(m, n, k)}")
            out = gemm_bf16_w12bit(x, packed)
            self.assertIsNotNone(out, f"shape={(m, n, k)}")
            ref = torch.matmul(x, w.T)
            cos = F.cosine_similarity(
                ref.float().flatten(), out.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.9999, f"shape={(m, n, k)} cos={cos}")

        # Standalone BK=128 kernel path via allow_small_shape=True
        w_k128 = torch.randn((4096, 3456), dtype=torch.bfloat16, device="cuda") * 0.02
        x_k128 = torch.randn((8, 3456), dtype=torch.bfloat16, device="cuda") * 0.5
        p_k128 = pack_dense(w_k128, allow_small_shape=True)
        out_k128 = gemm_bf16_w12bit(x_k128, p_k128)
        self.assertIsNotNone(out_k128)
        self.assertGreater(
            F.cosine_similarity(
                torch.matmul(x_k128, w_k128.T).float().flatten(),
                out_k128.float().flatten(),
                dim=0,
            ).item(),
            0.9999,
        )

        # Bias support (M=8 active, M=32 delegates to None for N<16384)
        x_b = torch.randn((8, 4096), dtype=torch.bfloat16, device="cuda") * 0.5
        w_b = torch.randn((12288, 4096), dtype=torch.bfloat16, device="cuda") * 0.02
        bias_b = torch.randn((12288,), dtype=torch.bfloat16, device="cuda") * 0.1
        packed_b = pack_dense(w_b)
        out_b = gemm_bf16_w12bit(x_b, packed_b, bias=bias_b)
        self.assertIsNotNone(out_b)
        self.assertGreater(
            F.cosine_similarity(
                F.linear(x_b, w_b, bias_b).float().flatten(),
                out_b.float().flatten(),
                dim=0,
            ).item(),
            0.9999,
        )
        self.assertIsNone(
            gemm_bf16_w12bit(
                torch.randn((32, 4096), dtype=torch.bfloat16, device="cuda"),
                packed_b,
                bias=bias_b,
            )
        )

        # CUDA Graph capture & bit-exact replay
        x_g = torch.randn((8, 2048), dtype=torch.bfloat16, device="cuda") * 0.5
        w_g = torch.randn((6176, 2048), dtype=torch.bfloat16, device="cuda") * 0.02
        p_g = pack_dense(w_g)
        ref_g = gemm_bf16_w12bit(x_g, p_g)
        torch.cuda.synchronize()
        holder = {}
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            holder["y"] = gemm_bf16_w12bit(x_g, p_g)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(ref_g, holder["y"]))


if __name__ == "__main__":
    unittest.main()
