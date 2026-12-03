# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Paddle 式 decoder 层边界激活 offload(graph-free)。

`recompute_granularity=full` 下每层是一个 checkpoint,其 **输入** 是外层 forward 里唯一被
save_for_backward 的大激活(经 checkpoint 的 InputStash 保存)。本模块提供一个
`saved_tensors_hooks` 上下文,把 **被选中层** 的边界输入搬到 pinned CPU、反向搬回——等价于
PaddleFleet 的 `decoderlayer_act_offload_settings`(整层 recompute + `offload_indices=[0]`)。

与 TE `cpu_offloading` 不同:不使用 (group,count) 状态机,故与 recompute 天然兼容
(cpu_offloading 与 recompute 互斥正因那套计数器在反向重算时错位);也不依赖 CUDA graph
(`fine_grained_activation_offloading` 才强绑 graph)。

层选择对齐 Paddle 的 type=mod / layer_idxs;边界输入靠 "shape == 外层输入 shape" 识别(比字节
阈值稳,能滤掉 context/rotary 等),按保存顺序计数映射到全局 layer index。假定每层一个边界输入
(标准 decoder + recompute_num_layers=1 成立;携带同形 context 的混合层建议用 "all")。
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Callable

import torch


def parse_offload_layers(spec: str) -> Callable[[int], bool]:
    """把 Paddle 式选择串解析成谓词 f(global_layer_idx)->bool。

    "all" -> 每层;"mod:N:R" -> idx % N == R;"i0,i1,..." -> idx 在显式集合里。
    """
    spec = (spec or "all").strip()
    if spec == "all":
        return lambda i: True
    if spec.startswith("mod:"):
        _, n_str, r_str = spec.split(":")
        n, r = int(n_str), int(r_str)
        if n <= 0:
            raise ValueError(f"decoderlayer_act_offload_layers mod:N:R needs N>0, got {spec!r}")
        return lambda i, n=n, r=r: i % n == r
    idxs = {int(x) for x in spec.replace(" ", "").split(",") if x != ""}
    return lambda i, s=idxs: i in s


class _PinnedPool:
    """按 (shape, dtype) 复用 pinned host 缓冲,避免每张量 cudaHostAlloc。"""

    def __init__(self) -> None:
        self._free: dict = {}
        self._lock = threading.Lock()

    def get(self, shape, dtype):
        key = (tuple(shape), dtype)
        with self._lock:
            bucket = self._free.get(key)
            if bucket:
                return bucket.pop()
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)

    def put(self, buf) -> None:
        key = (tuple(buf.shape), buf.dtype)
        with self._lock:
            self._free.setdefault(key, []).append(buf)


@contextmanager
def decoderlayer_act_offload_context(config, input_shape, layer_offset: int = 0):
    """在 full-recompute 的 checkpointed forward 外包一层,offload 被选中层的边界输入。

    Args:
        config: TransformerConfig,读 `decoderlayer_act_offload_layers`。
        input_shape: 外层输入 hidden_states 的 shape;各层边界输入与它同形,用于识别。
        layer_offset: PP 下本 stage 的全局层偏移,用于把本地计数换成全局 layer index。
    """
    selected = parse_offload_layers(getattr(config, "decoderlayer_act_offload_layers", "all"))
    pool = _PinnedPool()
    want = tuple(input_shape)
    counter = {"n": 0}

    def pack(t):
        if t.is_cuda and tuple(t.shape) == want:
            idx = layer_offset + counter["n"]
            counter["n"] += 1
            if selected(idx):
                buf = pool.get(t.shape, t.dtype)
                buf.copy_(t)  # 阻塞 D2H,值精确
                return (t.device, buf)
        return (None, t)

    def unpack(s):
        dev, data = s
        if dev is None:
            return data
        gpu = data.to(dev)  # 阻塞 H2D
        pool.put(data)
        return gpu

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield
