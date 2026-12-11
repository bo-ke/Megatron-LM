# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""V4.1 execution on HybridStack, with shared state explicit at every replay boundary."""

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field, replace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from megatron.core.extensions.transformer_engine import te_checkpoint
from megatron.core.fp8_utils import get_fp8_context, get_fp8_recipe, is_first_last_bf16_layer
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_stack_adapter import HybridStackForwardContext
from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
from megatron.core.transformer.experimental_attention_variant.csa2_module_spec import (
    csa2_layer_spec,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_candidates import (
    csa2_recompute_context,
)
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexerLossAutoScaler,
    DSAIndexerLossLoggingHelper,
)
from megatron.core.transformer.moe.moe_layer import moe_checkpoint_experts_context
from megatron.core.transformer.state_boundary import TensorField
from megatron.core.transformer.stateful_module import (
    StatefulGraphs,
    StatefulModule,
    _checkpoint_contexts,
)

from .state import V41StateCodec


def parse_layer_spec(spec: str | None, *, odd_only: bool = True) -> set[int] | None:
    """Parse a layer spec into physical layer IDs (``{-1}`` for ``'all'``), or ``None`` if off."""
    if not spec:
        return None
    s = spec.strip().lower()
    if s in ('', 'false', 'none', 'off'):
        return None
    if s in ('all', 'true', 'yes', 'on'):
        return {-1}
    ids: set[int] = set()
    for part in s.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            lo_s, hi_s = part.split('-', 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo < 0 or lo > hi:
                raise ValueError(f"Invalid layer range in spec: {part!r}")
            for i in range(lo, hi + 1):
                if not odd_only or (i % 2 == 1):
                    ids.add(i)
        else:
            i = int(part)
            if i < 0 or (odd_only and i % 2 != 1):
                raise ValueError(
                    f"Expected non-negative {'odd MoE ' if odd_only else ''}layer ID, got {i}"
                )
            ids.add(i)
    return ids if ids else None


def layer_matches_spec(layer_id: int, parsed: set[int] | None, *, odd_only: bool = True) -> bool:
    """Return whether zero-based physical ``layer_id`` matches ``parsed``."""
    if parsed is None:
        return False
    if odd_only and (layer_id % 2 != 1):
        return False
    return (-1 in parsed) or (layer_id in parsed)


class _PinnedOffloadPool:
    """Per-shape pinned CPU buffer pool with event-gated recycling for async H2D/D2H."""

    def __init__(self) -> None:
        self._free: dict[tuple, list[torch.Tensor]] = {}
        self._pending: dict[tuple, deque[tuple[torch.cuda.Event, torch.Tensor]]] = {}
        self._d2h_streams: dict[int, torch.cuda.Stream] = {}
        self._h2d_streams: dict[int, torch.cuda.Stream] = {}

    def d2h_stream(self, device: torch.device) -> torch.cuda.Stream:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        stream = self._d2h_streams.get(idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._d2h_streams[idx] = stream
        return stream

    def h2d_stream(self, device: torch.device) -> torch.cuda.Stream:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        stream = self._h2d_streams.get(idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._h2d_streams[idx] = stream
        return stream

    def acquire(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        key = (tuple(shape), dtype)
        pending = self._pending.get(key)
        free = self._free.setdefault(key, [])
        if pending:
            while pending and pending[0][0].query():
                _, buf = pending.popleft()
                free.append(buf)
        if free:
            return free.pop()
        return torch.empty(shape, dtype=dtype, device='cpu', pin_memory=True)

    def release_after(self, ev: torch.cuda.Event, buf: torch.Tensor) -> None:
        key = (tuple(buf.shape), buf.dtype)
        self._pending.setdefault(key, deque()).append((ev, buf))


_CKPT_OFFLOAD_POOL = _PinnedOffloadPool()
_PENDING_LEAF_RELEASES: deque[
    tuple[torch.cuda.Event, torch.cuda.Event | None, torch.Tensor]
] = deque()


def _drain_pending_leaf_releases(max_keep: int = 2) -> None:
    while _PENDING_LEAF_RELEASES:
        d2h_ev, fwd_ev, _ = _PENDING_LEAF_RELEASES[0]
        if d2h_ev.query() and (fwd_ev is None or fwd_ev.query()):
            _, _, leaf = _PENDING_LEAF_RELEASES.popleft()
            if leaf.untyped_storage().nbytes() > 0:
                leaf.untyped_storage().resize_(0)
        else:
            break
    while len(_PENDING_LEAF_RELEASES) > max_keep:
        d2h_ev, fwd_ev, leaf = _PENDING_LEAF_RELEASES.popleft()
        d2h_ev.synchronize()
        if fwd_ev is not None:
            fwd_ev.synchronize()
        if leaf.untyped_storage().nbytes() > 0:
            leaf.untyped_storage().resize_(0)


class _PrefetchTrigger(torch.autograd.Function):
    """Autograd hook that triggers H2D prefetch of the preceding offloaded checkpoint input."""

    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, prev: dict | None):
        ctx.prev = prev
        return hidden_states.view_as(hidden_states)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        prev = ctx.prev
        ctx.prev = None
        if prev is not None:
            _prefetch_offloaded_hidden(prev)
        return grad_output, None


def _prefetch_offloaded_hidden(st: dict | None) -> None:
    """Asynchronously prefetch the previous layer's offloaded hidden state onto GPU."""
    if st is None or st['gpu_prefetch'] is not None or st['cpu'] is None:
        return
    h2d = _CKPT_OFFLOAD_POOL.h2d_stream(st['device'])
    with torch.no_grad(), torch.cuda.stream(h2d):
        h2d.wait_event(st['d2h_ev'])
        st['gpu_prefetch'] = st['cpu'].to(st['device'], non_blocking=True)
        h2d_ev = torch.cuda.Event()
        h2d_ev.record(h2d)
        st['h2d_ev'] = h2d_ev
    _CKPT_OFFLOAD_POOL.release_after(h2d_ev, st['cpu'])
    st['cpu'] = None


def _run_checkpoint_with_offloaded_hidden(
    region: StatefulModule,
    hidden_states: torch.Tensor,
    values: dict,
    context: 'V41ForwardContext',
    *,
    use_te_fp8: bool,
    tp_group,
) -> tuple[torch.Tensor, dict]:
    """Run non-reentrant checkpoint while offloading the large 4xH boundary input to pinned CPU."""
    packed_vals = region.inputs.pack(values)
    device = hidden_states.device
    release_leaf = (
        context.owns_input_leaf
        and hidden_states.is_cuda
        and hidden_states.is_leaf
        and hidden_states.requires_grad
        and hidden_states.untyped_storage().nbytes() > 0
    )
    cpu_buf = _CKPT_OFFLOAD_POOL.acquire(tuple(hidden_states.shape), hidden_states.dtype)
    d2h = _CKPT_OFFLOAD_POOL.d2h_stream(device)
    cur = torch.cuda.current_stream(device)
    d2h.wait_stream(cur)
    d2h_ev = torch.cuda.Event()
    with torch.no_grad(), torch.cuda.stream(d2h):
        cpu_buf.copy_(hidden_states.detach(), non_blocking=True)
        d2h_ev.record(d2h)
    hidden_states.record_stream(cur)
    hidden_states.record_stream(d2h)

    box = [hidden_states]
    state = {
        'cpu': cpu_buf,
        'd2h_ev': d2h_ev,
        'h2d_ev': None,
        'gpu_prefetch': None,
        'device': device,
        'requires_grad': bool(hidden_states.requires_grad),
        'called': False,
        'prev': context.offload_prev,
    }
    context.offload_prev = state

    def _wrapped(*pvals):
        if not state['called']:
            state['called'] = True
            inp = box[0]
            box[0] = None
            out = region(inp, *pvals)
            if release_leaf:
                fwd_ev = torch.cuda.Event()
                fwd_ev.record(torch.cuda.current_stream(state['device']))
                context.pending_leaf_releases.append((d2h_ev, fwd_ev, inp))
            return out
        _prefetch_offloaded_hidden(state['prev'])
        state['prev'] = None
        cur_s = torch.cuda.current_stream(state['device'])
        if state['gpu_prefetch'] is not None:
            cur_s.wait_event(state['h2d_ev'])
            inp = state['gpu_prefetch']
            state['gpu_prefetch'] = None
            inp.record_stream(cur_s)
        else:
            cur_s.wait_event(state['d2h_ev'])
            with torch.no_grad():
                inp = state['cpu'].to(state['device'], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(cur_s)
            _CKPT_OFFLOAD_POOL.release_after(ev, state['cpu'])
            state['cpu'] = None
        if state['requires_grad'] and not inp.requires_grad:
            inp.requires_grad_(True)
        return region(inp, *pvals)

    if use_te_fp8:
        result = te_checkpoint(
            _wrapped,
            False,
            get_cuda_rng_tracker,
            tp_group,
            *packed_vals,
            use_reentrant=False,
        )
    else:
        result = torch_checkpoint(
            _wrapped, *packed_vals, use_reentrant=False, context_fn=_checkpoint_contexts
        )
    return region.restore_result(result, values)


@dataclass
class V41ForwardContext(HybridStackForwardContext):
    """Microbatch-local tensors; a module never caches this object."""

    codec: V41StateCodec | None = None
    values: dict = field(default_factory=dict)
    hashes: torch.Tensor | None = None
    hasher: nn.Module | None = None
    capture: dict | None = None
    offload_prev: dict | None = None
    owns_input_leaf: bool = False
    pending_leaf_releases: list[
        tuple[torch.cuda.Event, torch.cuda.Event | None, torch.Tensor]
    ] = field(default_factory=list)


class _LayerRegion(nn.Module):
    """Rebuild mutable state from tensor arguments on every forward and replay."""

    def __init__(self, layer, codec, kwargs, loss, *, cache_recompute: bool = False):
        super().__init__()
        self.layer, self.codec, self.kwargs, self.loss = layer, codec, kwargs, loss
        self.training = layer.training
        self._cache_recompute = cache_recompute
        self._recompute_cache = {} if cache_recompute else None
        self._engram_replay_cache = (
            {'emb_cpu': None, 'calls': 0}
            if getattr(layer, 'engram', None) is not None
            else None
        )
        self._call_count = 0

    def forward(self, hidden, values):
        """Export the objective so logging and loss scaling execute only once."""
        boundary = self.layer.layer_number - 1
        csa, mhc, packed = self.codec.restore(values, boundary)
        if self._cache_recompute:
            is_replay = self._call_count > 0
            self._call_count += 1
            recompute_ctx = csa2_recompute_context(self._recompute_cache, is_replay=is_replay)
        else:
            recompute_ctx = nullcontext()
        # Checkpoint replay runs after the stack's per-layer FP8 context has exited.
        with recompute_ctx, get_fp8_context(self.layer.config, boundary):
            engram = getattr(self.layer, 'engram', None)
            if engram is not None:
                mask = csa.thd_layout.valid_tokens.unsqueeze(0) if packed is not None else None
                replay_cache = self._engram_replay_cache if torch.is_grad_enabled() else None
                hidden = engram(
                    hidden,
                    values['hashes'],
                    mask,
                    replay_cache=replay_cache,
                    offload_pool=_CKPT_OFFLOAD_POOL,
                )
            moe_padding_mask = (
                (~csa.thd_layout.valid_tokens).unsqueeze(0)
                if (boundary % 2 == 1 and packed is not None and csa.thd_layout is not None)
                else None
            )
            hidden, _ = self.layer(
                hidden_states=hidden,
                cross_layer_state=csa,
                mhc_state=mhc,
                packed_seq_params=packed,
                padding_mask=moe_padding_mask,
                **self.kwargs,
            )
        return hidden, self.codec.snapshot(csa, mhc, values, boundary + 1, loss=self.loss)


class DeepSeekV41Adapter:
    """Model-owned layer execution; the generic stack retains its sole layer loop."""

    def __init__(
        self,
        config,
        *,
        layer_type_list,
        pp_layer_offset,
        pre_process,
        post_process,
        is_mtp_layer,
        pg_collection,
    ):
        if is_mtp_layer:
            raise ValueError('V4.1 backbone integration does not include MTP or DSpark')
        expected = ('VE' * (config.num_layers // 2))[
            pp_layer_offset : pp_layer_offset + len(layer_type_list)
        ]
        if ''.join(layer_type_list) != expected:
            raise ValueError('V4.1 uses an explicit VE pair per logical block')
        self.config = config
        self.start, self.end = pp_layer_offset, pp_layer_offset + len(layer_type_list)
        self.pre_process, self.post_process = pre_process, post_process
        self.pg_collection = pg_collection
        # Captures retain independent slots and static profiles, never caller activations.
        self.graphs = {}
        self._next_slot = {}
        self._skip_recompute_layers = parse_layer_spec(
            getattr(config, 'recompute_skip_layers', ''), odd_only=True
        )

    def prepare_forward(self, hidden_states, packed_seq_params, inference_context, context):
        """Validate explicit state supplied by the model wrapper or pipeline receiver."""
        if inference_context is not None:
            raise NotImplementedError('V4.1 draft supports training/full-sequence evaluation')
        if not isinstance(context, V41ForwardContext) or context.codec is None:
            raise ValueError('V4.1 requires a model-owned tensor-state forward context')
        context.cross_layer_state, context.mhc_state, _ = context.codec.restore(
            context.values, self.start
        )
        return context

    def _prepare_region(self, layer, hidden, context, kwargs, loss, *, cache_recompute: bool = False):
        kwargs = dict(kwargs)
        kwargs.pop('packed_seq_params', None)
        kwargs.pop('mhc_recompute_manager', None)
        kwargs.pop('padding_mask', None)
        boundary = layer.layer_number - 1
        values = context.codec.snapshot(
            context.cross_layer_state, context.mhc_state, context.values, boundary
        )
        inputs = context.codec.schema(boundary).fields
        if getattr(layer, 'engram', None) is not None:
            values['hashes'] = context.hashes
            inputs = (
                *inputs,
                TensorField(
                    'hashes', tuple(context.hashes.shape), torch.int64, 'contiguous', False
                ),
            )
        out_fields = context.codec.schema(boundary + 1, loss=loss).fields
        region = _LayerRegion(layer, context.codec, kwargs, loss, cache_recompute=cache_recompute)
        return StatefulModule(region, inputs, out_fields), values

    def run_layer(self, layer, hidden_states, context, **kwargs):
        """Run eagerly, with explicit checkpointing, or in a prepared graph slot."""
        c, codec, csa = self.config, context.codec, context.cross_layer_state
        layer_id = layer.layer_number - 1
        loss = (
            layer_id in c.csa2_index_source_layers
            and layer.training
            and torch.is_grad_enabled()
            and (c.dsa_indexer_loss_coeff or 0) > 0
        )
        if getattr(layer, 'engram', None) is not None and context.hashes is None:
            layout = csa.thd_layout
            context.hashes = context.hasher(
                context.values['tokens'],
                None if layout is None else layout.valid_tokens.unsqueeze(0),
                None if layout is None else layout.sequence_ids.unsqueeze(0),
                cp_group=self.pg_collection.cp,
            )
        recompute = layer.training and c.recompute_granularity == 'full'
        graph_key = (layer_id, codec.shape, loss, layer.training)
        capture = context.capture is not None and layer_id in context.capture['layers']
        if capture and layer_id % 2:
            raise ValueError('Variable-token MoE execution remains outside layer capture')
        skip_layer_recompute = (
            recompute
            and not capture
            and graph_key not in self.graphs
            and torch.is_grad_enabled()
            and hidden_states.is_cuda
            and layer_matches_spec(layer_id, self._skip_recompute_layers, odd_only=True)
        )
        if skip_layer_recompute:
            recompute = False
        if recompute or graph_key in self.graphs or capture:
            cache_recompute = (
                recompute
                and torch.is_grad_enabled()
                and graph_key not in self.graphs
                and not capture
                and layer_id in c.csa2_index_source_layers
                and bool(getattr(c, 'csa2_cache_recompute', True))
            )
            region, values = self._prepare_region(
                layer, hidden_states, context, kwargs, loss, cache_recompute=cache_recompute
            )
            if capture:
                if recompute:
                    raise ValueError(
                        'Full recompute and layer capture are separate execution profiles'
                    )
                if getattr(layer, 'engram', None) is not None:
                    raise ValueError(
                        'Variable-split Engram EP lookup remains outside layer capture'
                    )
                capture_kwargs = {}
                if c.fp8:
                    if context.capture['backend'] != 'transformer_engine':
                        raise ValueError('V4.1 FP8 layer capture requires the TE graph backend')
                    capture_kwargs = dict(
                        fp8_enabled=not is_first_last_bf16_layer(c, layer_id),
                        fp8_recipe=get_fp8_recipe(c),
                        fp8_group=self.pg_collection.tp,
                    )
                self.graphs[graph_key] = StatefulGraphs(
                    region,
                    hidden_states,
                    values,
                    slots=context.capture['slots'],
                    backend=context.capture['backend'],
                    capture_kwargs=capture_kwargs,
                )
                self._next_slot[graph_key] = (0, context.capture['slots'])
            graph = self.graphs.get(graph_key)
            if graph is None:
                # Blockwise/MXFP8 without transpose cache has no delayed-amax state and avoids
                # te_checkpoint's columnwise_usage mismatch between forward and replay.
                use_te_ckpt = bool(c.fp8) and not (
                    getattr(c, 'disable_parameter_transpose_cache', False)
                    and getattr(c, 'fp8_recipe', None) in ('blockwise', 'mxfp8')
                )
                if (
                    recompute
                    and torch.is_grad_enabled()
                    and hidden_states.is_cuda
                    and bool(getattr(c, 'recompute_offload_inputs', False))
                ):
                    hidden_states, values = _run_checkpoint_with_offloaded_hidden(
                        region,
                        hidden_states,
                        values,
                        context,
                        use_te_fp8=use_te_ckpt,
                        tp_group=self.pg_collection.tp,
                    )
                elif recompute and use_te_ckpt:
                    result = te_checkpoint(
                        region,
                        False,
                        get_cuda_rng_tracker,
                        self.pg_collection.tp,
                        hidden_states,
                        *region.inputs.pack(values),
                        use_reentrant=False,
                    )
                    hidden_states, values = region.restore_result(result, values)
                else:
                    hidden_states, values = region.run(hidden_states, values, recompute=recompute)
            else:
                slot, slots = self._next_slot[graph_key]
                hidden_states, values = graph.run(hidden_states, values, slot=slot)
                self._next_slot[graph_key] = ((slot + 1) % slots, slots)
            csa, mhc, _ = codec.restore(values, layer_id + 1)
            objective = values.pop('indexer_loss', None)
            context.cross_layer_state, context.mhc_state, context.values = csa, mhc, values
        else:
            csa.indexer_loss = None
            if getattr(layer, 'engram', None) is not None:
                layout = csa.thd_layout
                hidden_states = layer.engram(
                    hidden_states,
                    context.hashes,
                    None if layout is None else layout.valid_tokens.unsqueeze(0),
                )
            layer_kwargs = dict(kwargs)
            layer_kwargs.pop('padding_mask', None)
            if skip_layer_recompute:
                layer_kwargs.pop('mhc_recompute_manager', None)
            moe_padding_mask = (
                (~csa.thd_layout.valid_tokens).unsqueeze(0)
                if (layer_id % 2 == 1 and csa.thd_layout is not None)
                else None
            )
            experts_ctx = (
                moe_checkpoint_experts_context(c, layer_id)
                if (skip_layer_recompute and bool(getattr(c, 'recompute_experts_only_on_skip', True)))
                else nullcontext()
            )
            with experts_ctx:
                hidden_states, _ = layer(
                    hidden_states=hidden_states,
                    cross_layer_state=csa,
                    mhc_state=context.mhc_state,
                    padding_mask=moe_padding_mask,
                    **layer_kwargs,
                )
            if context.offload_prev is not None and torch.is_grad_enabled():
                hidden_states = _PrefetchTrigger.apply(hidden_states, context.offload_prev)
                context.offload_prev = None
            objective = csa.indexer_loss
            context.values = codec.snapshot(csa, context.mhc_state, context.values, layer_id + 1)
        if objective is not None:
            logged = objective.detach()
            if c.calculate_per_token_loss:
                count = (
                    context.values['cu'][-1]
                    if codec.shape.packed
                    else codec.shape.sequence * codec.shape.batch
                )
                logged = logged / count
            DSAIndexerLossLoggingHelper.save_loss_to_tracker(
                loss=logged,
                layer_number=layer_id + 1,
                num_layers=c.num_layers,
                reduce_group=self.pg_collection.cp if codec.shape.cp_size > 1 else None,
            )
            hidden_states = DSAIndexerLossAutoScaler.apply(hidden_states, objective)
        # Do not retain retired producers or layer objectives through subsequent forwards.
        csa = context.cross_layer_state
        csa.indexer_loss = None
        if 'global_kv' not in context.values:
            csa.global_kv = csa.global_kv_flat = None
        if 'indexer_k' not in context.values:
            csa.indexer_k = csa.indexer_k_flat = None
        if 'tokens' not in context.values:
            context.hashes = None
        return hidden_states

    def finalize_forward(self, output, context):
        """Keep the ordinary stack contract; the model owns pipeline publication."""
        if context.pending_leaf_releases:
            _PENDING_LEAF_RELEASES.extend(context.pending_leaf_releases)
            context.pending_leaf_releases.clear()
        if _PENDING_LEAF_RELEASES:
            _drain_pending_leaf_releases(max_keep=2)
        return output


deepseek_v41_stack_spec = replace(
    hybrid_stack_spec,
    submodules=replace(
        hybrid_stack_spec.submodules, csa2_layer=csa2_layer_spec, forward_adapter=DeepSeekV41Adapter
    ),
)
