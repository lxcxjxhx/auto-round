# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

pytest.importorskip("triton")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")


@pytest.mark.parametrize("dtype,value", [(torch.float32, 0.1), (torch.float16, 0.1), (torch.bfloat16, 3.1)])
@pytest.mark.parametrize("quest", [True, False])
def test_mxfp4_forward_kernel_constant_groups_have_no_nan(dtype, value, quest):
    from auto_round.algorithms.transforms.hadamard.utils.triton.mxfp4 import (
        mxfp4_forward_kernel_wrapper,
    )

    hadamard = torch.ones((32, 32), device="cuda", dtype=dtype) / math.sqrt(32.0)
    # Single-active-channel input transforms to a constant group, whose exact
    # variance (quest=True) and max (quest=False) are both at numerical edges.
    x = torch.zeros((32, 32), device="cuda", dtype=dtype)
    x[:, 0] = value

    out, clip_mask = mxfp4_forward_kernel_wrapper(
        x, hadamard, return_clip_mask=True, quest=quest
    )

    assert torch.isfinite(out).all()
    assert clip_mask.dtype == torch.bool


def test_mxfp4_forward_kernel_zero_group_is_not_clipped():
    from auto_round.algorithms.transforms.hadamard.utils.triton.mxfp4 import (
        mxfp4_forward_kernel_wrapper,
    )

    hadamard = torch.ones((32, 32), device="cuda", dtype=torch.float32) / math.sqrt(32.0)
    x = torch.zeros((32, 32), device="cuda", dtype=torch.float32)

    out, clip_mask = mxfp4_forward_kernel_wrapper(x, hadamard, return_clip_mask=True, quest=False)

    assert torch.isfinite(out).all()
    assert torch.equal(out, torch.zeros_like(out))
    assert clip_mask.all()
