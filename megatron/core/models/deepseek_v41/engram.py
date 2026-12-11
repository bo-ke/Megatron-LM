# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Trainable conditional memory, sharded over the explicit expert parallel group."""

from dataclasses import asdict
from types import SimpleNamespace

import torch
from torch import nn

from megatron.core.models.deepseek_v41.engram_hash import EngramLayout, compute_hash_multipliers
from megatron.core.models.engram.distributed_embedding import EPShardedMultiTableEmbedding
from megatron.core.transformer.experimental_attention_variant.csa_utils.cp_utils import (
    exchange_cp_boundary_hidden,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.utils import get_pg_size


class EngramHasher(nn.Module):
    """Stateless hashing with explicit document boundaries and contiguous CP history."""

    def __init__(self, options, token_map: torch.Tensor) -> None:
        super().__init__()
        args = SimpleNamespace(**{"engram_" + k: v for k, v in asdict(options).items()})
        self.layout = EngramLayout.from_args(args)
        vocab = options.compressed_vocab_size
        if token_map.ndim != 1 or token_map.min() < 0 or token_map.max() + 1 != vocab:
            raise ValueError("Engram token map does not match the compressed vocabulary")
        self.pad_id = int(token_map[options.pad_token_id])
        self.register_buffer("token_map", token_map.long())
        self.register_buffer("primes", torch.tensor(self.layout.primes, dtype=torch.long))
        flat = self.primes.flatten(1)
        offsets = torch.cat((torch.zeros_like(flat[:, :1]), flat.cumsum(-1)[:, :-1]), -1)
        if tuple(flat.sum(-1).tolist()) != self.layout.num_embeddings:
            raise ValueError("Engram table row counts must equal their prime bucket layout")
        self.register_buffer("offsets", offsets)
        self.register_buffer(
            "multipliers",
            compute_hash_multipliers(self.layout.layer_ids, self.layout.max_ngram_size, vocab),
        )

    def forward(self, token_ids, token_mask=None, sequence_ids=None, *, cp_group=None):
        """Return [batch, sequence, layer, hash-head] addresses, with causal padding."""
        local_length = token_ids.shape[1]
        halo = self.layout.max_ngram_size - 1
        if get_pg_size(cp_group) > 1:
            # Exchange only the maximum n-gram history; never gather a long-context batch.
            valid = torch.ones_like(token_ids) if token_mask is None else token_mask.long()
            sequence_ids = torch.zeros_like(token_ids) if sequence_ids is None else sequence_ids
            rows = torch.stack((token_ids, valid, sequence_ids), -1).transpose(0, 1).contiguous()
            if local_length >= halo:
                prefix = exchange_cp_boundary_hidden(rows, 1, halo, cp_group)
            else:
                # Tiny CP shards may need more than one left neighbor, but this gather is
                # bounded by cp_size * (max_ngram_size - 1) tokens per batch item.
                peers = [torch.empty_like(rows) for _ in range(cp_group.size())]
                torch.distributed.all_gather(peers, rows, group=cp_group)
                prefix = rows.new_zeros((halo, *rows.shape[1:]))
                preceding = torch.cat(peers[: cp_group.rank()]) if cp_group.rank() else rows[:0]
                count = min(halo, preceding.shape[0])
                if count:
                    prefix[-count:] = preceding[-count:]
            rows = torch.cat((prefix, rows)).transpose(0, 1)
            token_ids, token_mask, sequence_ids = rows.unbind(-1)
            token_mask = token_mask.bool()
        compressed = self.token_map[token_ids]
        if token_mask is not None:
            compressed = compressed.masked_fill(~token_mask, -1)
        batch, length = token_ids.shape
        positions = torch.arange(length, device=token_ids.device).expand(batch, -1)
        blocked = torch.zeros_like(token_ids, dtype=torch.bool)
        tokens = []
        for shift in range(self.layout.max_ngram_size):
            source_pos = (positions - shift).clamp_min(0)
            source = compressed.gather(1, source_pos)
            blocked = blocked | (positions < shift) | (source == -1)
            if sequence_ids is not None:
                blocked = blocked | (sequence_ids.gather(1, source_pos) != sequence_ids)
            tokens.append(torch.where(blocked, self.pad_id, source))
        products = torch.stack(tokens, -1).unsqueeze(2) * self.multipliers
        rolling, hashes = products[..., 0], []
        for i in range(1, self.layout.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return (torch.cat(hashes, -1) + self.offsets)[:, -local_length:]


class EngramEmbedding(EPShardedMultiTableEmbedding):
    """V4.1's fused table, using variable-split EP lookups and exact logical row sharding."""

    def __init__(self, config, rows, width, pg_collection) -> None:
        super().__init__(
            config,
            (rows,),
            width,
            config.init_method,
            ep_group=pg_collection.ep,
            tp_group=pg_collection.tp,
            expt_dp_group=pg_collection.expt_dp,
        )
        self.tp_group = pg_collection.tp

    def forward(self, ids):
        """Treat all V4.1 n-gram/head offsets as addresses in one fused table."""
        return super().forward(ids.unsqueeze(-1)).squeeze(-2)


def _engram_gate_chunk(
    h_bf16: torch.Tensor,
    kv_bf16: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    mask_c: torch.Tensor | None,
    n: int,
    hidden_size: int,
    eps: float,
) -> torch.Tensor:
    key_c, val_c = kv_bf16.split([n * hidden_size, hidden_size], dim=-1)
    key_c = key_c.float().unflatten(-1, (n, hidden_size))
    h_c = h_bf16.float().unflatten(-1, (n, hidden_size))
    rstd = (h_c.square().mean(-1) + eps).rsqrt() * (key_c.square().mean(-1) + eps).rsqrt()
    gamma = (q_weight.float() * k_weight.float()).view(n, hidden_size)
    dot = (h_c * gamma * key_c).sum(-1)
    dot = dot * rstd * hidden_size**-0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    if mask_c is not None:
        gate = gate.masked_fill(~mask_c.transpose(0, 1).unsqueeze(-1), 0)
    return (h_c + gate.unsqueeze(-1) * val_c.float().unsqueeze(-2)).flatten(-2).to(h_bf16.dtype)


class _ChunkedEngramGateFn(torch.autograd.Function):
    """Evaluate FP32 Engram gating in sequence chunks to bound transient FP32 activation memory."""

    @staticmethod
    def forward(
        ctx, hidden_states, kv, q_weight, k_weight, token_mask, n, hidden_size, eps, chunk
    ):
        ctx.n = n
        ctx.hidden_size = hidden_size
        ctx.eps = eps
        ctx.chunk = chunk
        ctx.has_mask = token_mask is not None
        if token_mask is not None:
            ctx.save_for_backward(hidden_states, kv, q_weight, k_weight, token_mask)
        else:
            ctx.save_for_backward(hidden_states, kv, q_weight, k_weight)
        seq_len = hidden_states.shape[0]
        out = torch.empty_like(hidden_states)
        with torch.no_grad():
            for s0 in range(0, seq_len, chunk):
                s1 = min(s0 + chunk, seq_len)
                mask_c = None if token_mask is None else token_mask[:, s0:s1]
                out[s0:s1] = _engram_gate_chunk(
                    hidden_states[s0:s1],
                    kv[s0:s1],
                    q_weight,
                    k_weight,
                    mask_c,
                    n,
                    hidden_size,
                    eps,
                )
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if ctx.has_mask:
            hidden_states, kv, q_weight, k_weight, token_mask = ctx.saved_tensors
        else:
            hidden_states, kv, q_weight, k_weight = ctx.saved_tensors
            token_mask = None
        seq_len = hidden_states.shape[0]
        chunk = ctx.chunk
        d_hidden = torch.empty_like(hidden_states) if ctx.needs_input_grad[0] else None
        d_kv = torch.empty_like(kv) if ctx.needs_input_grad[1] else None
        d_qw = torch.zeros_like(q_weight, dtype=torch.float32) if ctx.needs_input_grad[2] else None
        d_kw = torch.zeros_like(k_weight, dtype=torch.float32) if ctx.needs_input_grad[3] else None

        with torch.enable_grad():
            for s0 in range(0, seq_len, chunk):
                s1 = min(s0 + chunk, seq_len)
                h_c = hidden_states[s0:s1].detach().requires_grad_(ctx.needs_input_grad[0])
                kv_c = kv[s0:s1].detach().requires_grad_(ctx.needs_input_grad[1])
                qw_c = q_weight.detach().float().requires_grad_(ctx.needs_input_grad[2])
                kw_c = k_weight.detach().float().requires_grad_(ctx.needs_input_grad[3])
                mask_c = None if token_mask is None else token_mask[:, s0:s1]
                out_c = _engram_gate_chunk(
                    h_c, kv_c, qw_c, kw_c, mask_c, ctx.n, ctx.hidden_size, ctx.eps
                )
                inputs = []
                if ctx.needs_input_grad[0]:
                    inputs.append(h_c)
                if ctx.needs_input_grad[1]:
                    inputs.append(kv_c)
                if ctx.needs_input_grad[2]:
                    inputs.append(qw_c)
                if ctx.needs_input_grad[3]:
                    inputs.append(kw_c)
                grads = torch.autograd.grad(out_c, inputs, grad_out[s0:s1])
                idx = 0
                if ctx.needs_input_grad[0]:
                    d_hidden[s0:s1] = grads[idx]
                    idx += 1
                if ctx.needs_input_grad[1]:
                    d_kv[s0:s1] = grads[idx]
                    idx += 1
                if ctx.needs_input_grad[2]:
                    d_qw.add_(grads[idx].float())
                    idx += 1
                if ctx.needs_input_grad[3]:
                    d_kw.add_(grads[idx].float())
                    idx += 1

        return (
            d_hidden,
            d_kv,
            None if d_qw is None else d_qw.to(q_weight.dtype),
            None if d_kw is None else d_kw.to(k_weight.dtype),
            None,
            None,
            None,
            None,
            None,
        )


class Engram(MegatronModule):
    """Context-gated n-gram memory added to all mHC streams before attention."""

    def __init__(self, config, layout, layer_idx, pg_collection) -> None:
        super().__init__(config)
        self.tp_group = pg_collection.tp
        self.hash_index = layout.layer_ids.index(layer_idx)
        self.n = config.mhc_num_residual_streams
        self.hidden_size = config.hidden_size
        self.embed = EngramEmbedding(
            config, layout.num_embeddings[self.hash_index], layout.head_dim, pg_collection
        )
        width = (layout.max_ngram_size - 1) * layout.n_heads * layout.head_dim
        device = self.embed.tables[0].weight.device
        self.wkv = nn.Linear(
            width,
            (self.n + 1) * config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            device=device,
        )
        # Vector parameters follow the standard norm weight-decay/Muon policy.
        self.q_weight = nn.Parameter(
            torch.ones(self.n * config.hidden_size, dtype=config.params_dtype, device=device)
        )
        self.k_weight = nn.Parameter(torch.ones_like(self.q_weight))
        if config.perform_initialization:
            config.init_method(self.wkv.weight)

    def forward(
        self,
        hidden_states,
        hash_ids,
        token_mask=None,
        *,
        replay_cache: dict | None = None,
        offload_pool=None,
    ):
        """Preserve FP32 gating arithmetic and the reference signed-square-root gate."""
        is_frozen_embed = isinstance(self.embed, nn.Module) and not any(
            p.requires_grad for p in self.embed.parameters()
        )
        emb = None
        if replay_cache is not None and is_frozen_embed:
            if replay_cache["calls"] == 0:
                addresses = hash_ids[:, :, self.hash_index]
                with torch.no_grad():
                    emb = self.embed(addresses).flatten(-2)
                if emb.is_cuda and offload_pool is not None:
                    d2h = offload_pool.d2h_stream(emb.device)
                    pin = offload_pool.acquire(tuple(emb.shape), emb.dtype)
                    d2h.wait_stream(torch.cuda.current_stream(emb.device))
                    ev = torch.cuda.Event()
                    with torch.no_grad(), torch.cuda.stream(d2h):
                        pin.copy_(emb.detach(), non_blocking=True)
                        ev.record(d2h)
                    emb.record_stream(d2h)
                    replay_cache["emb_cpu"] = (pin, ev, True)
                else:
                    replay_cache["emb_cpu"] = (
                        emb.detach().to("cpu", non_blocking=False),
                        None,
                        False,
                    )
                replay_cache["calls"] = 1
            elif replay_cache["emb_cpu"] is not None:
                pin, ev, from_pool = replay_cache["emb_cpu"]
                cur = torch.cuda.current_stream(hidden_states.device)
                if ev is not None:
                    cur.wait_event(ev)
                emb = pin.to(hidden_states.device, non_blocking=True)
                replay_cache["emb_cpu"] = None
                if from_pool and offload_pool is not None:
                    h2d_ev = torch.cuda.Event()
                    h2d_ev.record(cur)
                    offload_pool.release_after(h2d_ev, pin)
                replay_cache["calls"] += 1
        if emb is None:
            addresses = hash_ids[:, :, self.hash_index]
            emb = self.embed(addresses).flatten(-2)

        kv = self.wkv(emb).transpose(0, 1)
        eps = self.config.layernorm_epsilon
        chunk = int(getattr(self.config, "engram_chunk_size", 4096))
        if chunk <= 0 or hidden_states.shape[0] <= chunk:
            return _engram_gate_chunk(
                hidden_states,
                kv,
                self.q_weight,
                self.k_weight,
                token_mask,
                self.n,
                self.hidden_size,
                eps,
            )
        return _ChunkedEngramGateFn.apply(
            hidden_states,
            kv,
            self.q_weight,
            self.k_weight,
            token_mask,
            self.n,
            self.hidden_size,
            eps,
            chunk,
        )
