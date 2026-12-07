import torch
import warnings
import torch._inductor.config as inductor_config
from tilelang_attnres import attn_res_tilelang, apply_attn_res

compile = torch.compile(apply_attn_res)

SHAPES = [
    (1280, 8, 7168),
    (2560, 4, 7168),
    (5120, 2, 7168),
    (10240, 1, 7168),
    (7680, 8, 768),
    (768, 1, 4096),
]
DTYPES = [torch.bfloat16, torch.float32]

def Tilelang(prefix_sum, block_residual, proj_weight, norm_weight):
    return attn_res_tilelang(prefix_sum, block_residual, proj_weight, norm_weight, eps=1e-6)

def Torch(prefix_sum, block_residual, proj_weight, norm_weight):
    return apply_attn_res(prefix_sum, block_residual, proj_weight, norm_weight)


def Torch_compile(prefix_sum, block_residual, proj_weight, norm_weight):
    return compile(prefix_sum, block_residual, proj_weight, norm_weight)

def init():
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.recompile_limit = 16
    if hasattr(inductor_config.triton, "coalesce_tiling_analysis"):
        inductor_config.triton.coalesce_tiling_analysis = False
    return SHAPES, DTYPES