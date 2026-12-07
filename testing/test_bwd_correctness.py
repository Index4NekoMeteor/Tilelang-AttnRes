import torch
from utils import check, rel
from tilelang.profiler.bench import do_bench
from testing.func import Tilelang, Torch, Torch_compile, init

SHAPES, DTYPES = init()

for dtype in DTYPES:
    for shape in SHAPES:
        torch.manual_seed(0)
        bs, N, H = shape
        prefix_sum = torch.randn(bs, H, dtype=dtype, device="cuda", requires_grad=True)
        block_residual = torch.randn(bs, N, H, dtype=dtype, device="cuda", requires_grad=True)
        proj_weight = torch.nn.Linear(H, 1, dtype=torch.float32, device="cuda")
        norm_weight = torch.nn.RMSNorm(H, dtype=torch.float32, device="cuda", eps=1e-6)
        norm_weight.variance_epsilon = norm_weight.eps
        dout = torch.randn(bs, H, dtype=dtype, device="cuda", requires_grad=True)

        def Tilelang_func():
            return torch.autograd.grad(
                Tilelang(prefix_sum, block_residual, proj_weight, norm_weight),                 
                [prefix_sum, block_residual, proj_weight.weight, norm_weight.weight], 
                dout
            )

        def Torch_func():
            return torch.autograd.grad(
                Torch(prefix_sum, block_residual, proj_weight, norm_weight),
                [prefix_sum, block_residual, proj_weight.weight, norm_weight.weight],
                dout
            )

        def Torch_compile_func():
            return torch.autograd.grad(
                Torch_compile(prefix_sum, block_residual, proj_weight, norm_weight),
                [prefix_sum, block_residual, proj_weight.weight, norm_weight.weight],
                dout,
            )

        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        r_tile = Tilelang_func()
        r_torch = Torch_func()
        r_comp = Torch_compile_func()

        print(f"\n=== dtype={dtype}, shape={list(shape)} ===")
        p1 = check("Tile-vs-Torch", r_tile, r_torch)
        p2 = check("Tile-vs-Compile", r_tile, r_comp)
        print(f"TileLang vs Torch: {'PASS' if p1 else 'FAIL'} | vs Compile: {'PASS' if p2 else 'FAIL'}")
