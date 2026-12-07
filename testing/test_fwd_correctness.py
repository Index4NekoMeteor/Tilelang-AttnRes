import torch
from utils import rel
from testing.func import Tilelang, Torch, Torch_compile, init

SHAPES, DTYPES = init()

for dtype in DTYPES:
    for shape in SHAPES:
        torch.manual_seed(0)
        bs, N, H = shape
        prefix_sum = torch.randn(bs, H, dtype=dtype, device="cuda")
        block_residual = torch.randn(bs, N, H, dtype=dtype, device="cuda")
        proj_weight = torch.nn.Linear(H, 1, dtype=torch.float32, device="cuda")
        norm_weight = torch.nn.RMSNorm(H, dtype=torch.float32, device="cuda", eps=1e-6)
        norm_weight.variance_epsilon = norm_weight.eps

        print(f"\n=== dtype={dtype}, shape={list(shape)} ===")

        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        r_tile = Tilelang(prefix_sum, block_residual, proj_weight, norm_weight)
        r_torch = Torch(prefix_sum, block_residual, proj_weight, norm_weight)
        r_comp = Torch_compile(prefix_sum, block_residual, proj_weight, norm_weight)

        atol = 0.01 if dtype == torch.float32 else 0.05
        p1 = torch.allclose(r_tile, r_torch, rtol=0.01, atol=atol)
        p2 = torch.allclose(r_tile, r_comp, rtol=0.01, atol=atol)
        print(f"rel_err   Tile-vs-Torch={rel(r_tile, r_torch):.3e}  Tile-vs-Compile={rel(r_tile, r_comp):.3e}")
        print(f"TileLang vs Torch: {'PASS' if p1 else 'FAIL'} | vs Compile: {'PASS' if p2 else 'FAIL'}")
