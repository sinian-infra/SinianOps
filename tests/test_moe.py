import unittest

import torch
import torch.nn.functional as F

from sinian_ops import is_ppu_headers_available
from sinian_ops.moe import (
    PackedMoeBF16_12Bit,
    moe_bf16_w12bit,
    pack_moe,
    supports_moe_shape,
    unpack_moe,
)


def _has_ppu_sm89() -> bool:
    if not torch.cuda.is_available() or not is_ppu_headers_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return (major * 10 + minor) >= 89


def _ref_moe_bf16(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    m, hidden_size = x.shape
    num_experts = w13.shape[0]
    inter_dim = w13.shape[1] // 2
    out = torch.zeros((m, hidden_size), dtype=torch.float32, device=x.device)
    x_f = x.float()
    for tok in range(m):
        for k in range(topk_ids.shape[1]):
            eid = int(topk_ids[tok, k].item())
            if eid < 0 or eid >= num_experts:
                continue
            w = float(topk_weights[tok, k].item()) * routed_scaling_factor
            gate = torch.matmul(x_f[tok], w13[eid, :inter_dim].float().T)
            up = torch.matmul(x_f[tok], w13[eid, inter_dim:].float().T)
            act = F.silu(gate) * up
            down = torch.matmul(act, w2[eid].float().T)
            out[tok] += w * down
    return out.to(torch.bfloat16)


class TestSinianOpsMoeContract(unittest.TestCase):
    def test_shape_contract(self):
        self.assertTrue(supports_moe_shape(256, 512, 2048))
        self.assertTrue(supports_moe_shape(8, 1024, 4096))
        self.assertTrue(supports_moe_shape(64, 128, 256))
        self.assertFalse(supports_moe_shape(8, 64, 2048))
        self.assertFalse(supports_moe_shape(8, 512, 128))


@unittest.skipUnless(_has_ppu_sm89(), "Requires PPU SM89+ with deep_gemm headers")
class TestSinianOpsMoePPU(unittest.TestCase):
    def test_pack_unpack_accuracy(self):
        torch.manual_seed(7)
        w13 = torch.randn((16, 512, 512), dtype=torch.bfloat16, device="cuda") * 0.02
        w2 = torch.randn((16, 512, 256), dtype=torch.bfloat16, device="cuda") * 0.02
        w13[:, :, ::19] = 0.0
        w2[:, ::13, :] = 0.0

        packed = pack_moe(w13, w2)
        self.assertIsInstance(packed, PackedMoeBF16_12Bit)
        self.assertLess(packed.nbytes, (w13.numel() + w2.numel()) * 2)

        w13_u, w2_u = unpack_moe(packed)
        self.assertTrue(
            torch.equal(w13_u[:, :, ::19], torch.zeros_like(w13[:, :, ::19]))
        )
        self.assertTrue(torch.equal(w2_u[:, ::13, :], torch.zeros_like(w2[:, ::13, :])))
        rel13 = (
            (w13_u.float() - w13.float()).norm() / w13.float().norm().clamp_min(1e-8)
        ).item()
        rel2 = (
            (w2_u.float() - w2.float()).norm() / w2.float().norm().clamp_min(1e-8)
        ).item()
        self.assertLess(rel13, 1e-4)
        self.assertLess(rel2, 1e-4)

    def test_multi_arch_ep_masking_and_cuda_graph(self):
        torch.manual_seed(123)
        configs = [
            (256, 2048, 512, 8, [1, 4, 16, 64, 192], 1.0),
            (8, 4096, 1024, 2, [1, 16, 64], 1.0),
            (64, 2048, 1024, 6, [8, 32], 2.5),
        ]
        for num_experts, hidden_size, inter_dim, topk, m_list, scale in configs:
            w13 = (
                torch.randn(
                    (num_experts, 2 * inter_dim, hidden_size),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                * 0.02
            )
            w2 = (
                torch.randn(
                    (num_experts, hidden_size, inter_dim),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                * 0.02
            )
            packed = pack_moe(w13, w2)
            self.assertIsNotNone(packed)

            for m in m_list:
                x = (
                    torch.randn((m, hidden_size), dtype=torch.bfloat16, device="cuda")
                    * 0.5
                )
                scores = torch.randn(
                    (m, num_experts), dtype=torch.float32, device="cuda"
                )
                tw, tids = torch.topk(torch.softmax(scores, dim=-1), k=topk, dim=-1)
                tids = tids.to(torch.int32)
                if m >= 4:
                    tids[0, 0] = -1
                    tids[1, -1] = num_experts

                out = moe_bf16_w12bit(x, packed, tw, tids, routed_scaling_factor=scale)
                self.assertIsNotNone(out)
                ref = _ref_moe_bf16(x, w13, w2, tw, tids, routed_scaling_factor=scale)
                cos = F.cosine_similarity(
                    ref.float().flatten(), out.float().flatten(), dim=0
                ).item()
                self.assertGreater(
                    cos,
                    0.9995,
                    f"cfg={(num_experts, hidden_size, inter_dim, topk, m)} cos={cos}",
                )

        # All-masked EP rank + compute-bound fallback + CUDA Graph bit-exactness
        w13_s = torch.randn((8, 512, 512), dtype=torch.bfloat16, device="cuda") * 0.02
        w2_s = torch.randn((8, 512, 256), dtype=torch.bfloat16, device="cuda") * 0.02
        p_s = pack_moe(w13_s, w2_s)

        x_ep = torch.randn((4, 512), dtype=torch.bfloat16, device="cuda")
        tw_ep = torch.full((4, 2), 0.5, dtype=torch.float32, device="cuda")
        tid_ep = torch.full((4, 2), -1, dtype=torch.int32, device="cuda")
        out_ep = moe_bf16_w12bit(x_ep, p_s, tw_ep, tid_ep)
        self.assertTrue(torch.equal(out_ep, torch.zeros_like(out_ep)))

        # Compute-bound guard (M*topk > 16*E)
        self.assertIsNone(
            moe_bf16_w12bit(
                torch.randn((128, 512), dtype=torch.bfloat16, device="cuda"),
                p_s,
                torch.full((128, 2), 0.5, dtype=torch.float32, device="cuda"),
                torch.randint(0, 8, (128, 2), dtype=torch.int32, device="cuda"),
            )
        )

        # CUDA Graph capture & replay bit-exactness
        x_g = torch.randn((8, 512), dtype=torch.bfloat16, device="cuda") * 0.5
        tid_g = torch.randint(0, 8, (8, 2), dtype=torch.int32, device="cuda")
        tw_g = torch.full((8, 2), 0.5, dtype=torch.float32, device="cuda")
        ref_g = moe_bf16_w12bit(x_g, p_s, tw_g, tid_g)
        torch.cuda.synchronize()
        holder = {}
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            holder["y"] = moe_bf16_w12bit(x_g, p_s, tw_g, tid_g)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(ref_g, holder["y"]))


if __name__ == "__main__":
    unittest.main()
