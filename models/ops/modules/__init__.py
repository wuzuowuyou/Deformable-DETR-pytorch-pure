# ------------------------------------------------------------------------------------------------
# Deformable DETR
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------------------------------
# Modified from https://github.com/chengdazhi/Deformable-Convolution-V2-PyTorch/tree/pytorch_1.0.0
# ------------------------------------------------------------------------------------------------

# Try to import CUDA version, fallback to pure PyTorch implementation
try:
    from .ms_deform_attn import MSDeformAttn
except (ImportError, ModuleNotFoundError) as e:
    print(f"CUDA MSDeformAttn not available ({e}), using pure PyTorch implementation")
    from .ms_deform_attn_pytorch import MSDeformAttnPytorch as MSDeformAttn

