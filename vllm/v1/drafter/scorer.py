# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A small approximate target that scores the drafts of a round.

The scorer is a few layers of the target, pruned and distilled, that predict
the target's next-token distribution at the draft positions. A drafter engine
started with `--scorer` runs it after every `propose()` and answers with the
acceptance confidences it gives the drafts, in place of the drafter's own.

It is served as what it is, a small model of the target's family:

  block path    the pending block [last sampled token, draft 1 .. draft k-1]
                runs through a stock model (here a Qwen3 of the scorer's
                width) in one pass of k tokens per session, over the paged KV
                cache and in a FULL CUDA graph, like a target's verify pass.
                Row j predicts the token draft j+1 stands for.
  context path  the keys and values of the verified positions are not the
                model's own: they are projected from the target's hidden
                states, which the target sends with every step. `_inject`
                writes them to the KV cache for the tokens of the step, all
                layers in one batched product. The block pass leaves its own
                keys and values past the verified prefix, where the next
                step's injection overwrites them, so nothing is rolled back.
  head          only the log-odds of each draft under the scorer are needed,
                so the logits are reduced where they are produced and no
                distribution is built.
  calibration   the log-odds become acceptance probabilities through the
                estimator vLLM fits online from the target's verdicts.

Checkpoint: a directory written by `export_scorer.py`: the model
(config.json, model.safetensors), the context path (context/context.safetensors,
in a directory of its own so that the model loader does not take it) and
scorer_config.json, which names the target and the layers whose hidden
states the scorer reads.
"""

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file

from vllm.compilation.backends import set_model_tag
from vllm.config import VllmConfig, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.model_loader import get_model
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
    _MAX_LOG_ODDS,
    _local_max_sumexp_kernel,
)
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

logger = init_logger(__name__)

_VOCAB_BLOCK_SIZE = 4096


def read_scorer_config(path: str) -> dict:
    """scorer_config.json of a scorer checkpoint."""
    file = Path(path) / "scorer_config.json"
    if not file.exists():
        raise ValueError(f"{path} is not a scorer checkpoint: no {file.name}")
    return json.loads(file.read_text())


class ContextPath(nn.Module):
    """Target hidden states -> the scorer's keys and values, for all layers."""

    def __init__(self, path: str, eps: float, dtype: torch.dtype):
        super().__init__()
        config = read_scorer_config(path)
        self.hidden_layers: tuple[int, ...] = tuple(config["hidden_layers"])
        self.hidden_size: int = config["target_hidden_size"]
        self.eps = eps
        weights = load_file(str(Path(path) / "context" / "context.safetensors"))
        self.register_buffer("norm", weights["norm.weight"].to(dtype))
        # [layers, hidden, keys | values]: one product gives both.
        kv = torch.cat([weights["k_proj.weight"], weights["v_proj.weight"]], dim=1)
        self.register_buffer("kv_proj", kv.transpose(1, 2).contiguous().to(dtype))
        self.kv_size: int = weights["k_proj.weight"].shape[1]
        # A layer that reads the token embeddings: its keys (normalized) and
        # values are a function of the token alone.
        self.has_embed_layer: bool = config["embed_table"]
        if self.has_embed_layer:
            self.register_buffer("embed_key", weights["embed_key"].to(dtype))
            self.register_buffer("embed_value", weights["embed_value"].to(dtype))

    def _rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        # In float32, as the model's own norms.
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y.to(x.dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden: torch.Tensor,
        k_norm: torch.Tensor,
        head_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`hidden`: [num_tokens, len(hidden_layers) * hidden_size]; `k_norm`:
        [len(hidden_layers), head_size], the layers' key norm weights. Returns
        keys (before RoPE) and values, [num_tokens, num_layers, kv_size]."""
        n = hidden.shape[0]
        x = hidden.view(n, len(self.hidden_layers), self.hidden_size)
        x = self._rms_norm(x) * self.norm
        kv = torch.bmm(x.transpose(0, 1), self.kv_proj).transpose(0, 1)
        key, value = kv.split(self.kv_size, dim=-1)
        key = key.reshape(n, len(self.hidden_layers), -1, head_size)
        key = (self._rms_norm(key) * k_norm[:, None]).flatten(2)
        if self.has_embed_layer:
            ids = input_ids.long()
            key = torch.cat([self.embed_key[ids][:, None], key], dim=1)
            value = torch.cat([self.embed_value[ids][:, None], value], dim=1)
        return key, value


@triton.jit(do_not_specialize=["num_tokens"])
def _score_kernel(
    features_ptr,
    features_stride,
    pred_ptr,
    pred_stride,
    conf_ptr,
    conf_stride,
    slope_ptr,
    intercepts_ptr,
    logits_ptr,
    logits_stride,
    tokens_ptr,
    local_max_ptr,
    local_max_stride,
    local_sumexp_ptr,
    local_sumexp_stride,
    rows_ptr,
    num_tokens,
    vocab_num_blocks,
    NUM_SPECULATIVE_STEPS: tl.constexpr,
    MAX_LOG_ODDS: tl.constexpr,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    """Per block row: the log-odds of its draft token under the scorer and
    the acceptance probability the estimator's coefficients give it."""
    token_idx = tl.program_id(0).to(tl.int64)
    if token_idx >= num_tokens:
        return
    row = tl.load(rows_ptr + token_idx).to(tl.int64)
    if row < 0:
        # A padded session of the graph.
        return
    step = token_idx % NUM_SPECULATIVE_STEPS
    batch_idx = token_idx // NUM_SPECULATIVE_STEPS

    blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
    blocks_mask = blocks < vocab_num_blocks
    maxes = tl.load(
        local_max_ptr + token_idx * local_max_stride + blocks,
        mask=blocks_mask,
        other=float("-inf"),
    )
    sumexps = tl.load(
        local_sumexp_ptr + token_idx * local_sumexp_stride + blocks,
        mask=blocks_mask,
        other=0.0,
    )
    global_max = tl.max(maxes, axis=0)
    total_sumexp = tl.sum(
        tl.where(blocks_mask, sumexps * tl.exp(maxes - global_max), 0.0), axis=0
    )

    # logit(p(d)) = (x_d - m) - log(sum_{z != d} e^(x_z - m)).
    token = tl.load(tokens_ptr + token_idx).to(tl.int64)
    shifted = (
        tl.load(logits_ptr + token_idx * logits_stride + token).to(tl.float32)
        - global_max
    )
    others = tl.maximum(total_sumexp - tl.exp(shifted), 0.0)
    feature = shifted - tl.log(others)
    feature = tl.minimum(tl.maximum(feature, -MAX_LOG_ODDS), MAX_LOG_ODDS)
    tl.store(features_ptr + row * features_stride + step, feature)

    prob = tl.sigmoid(tl.load(slope_ptr) * feature + tl.load(intercepts_ptr + step))
    tl.store(pred_ptr + row * pred_stride + step, prob)
    tl.store(conf_ptr + batch_idx * conf_stride + step, prob)


class TargetScorer(DraftModelSpeculator):
    """Hosted like a draft model (its own layers in the engine's KV cache,
    input buffers, CUDA graphs), which is what it derives from
    DraftModelSpeculator for. It drafts nothing: `score()` is its `propose()`.
    """

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        """`vllm_config`: the engine's config, with the scorer checkpoint as
        the draft model of its speculative config."""
        super().__init__(vllm_config, device)
        self.path = self.speculative_config.model
        self.k = self.num_speculative_steps
        hf_config = self.draft_model_config.hf_config
        self.context = ContextPath(self.path, hf_config.rms_norm_eps, self.dtype).to(
            device
        )
        self.hidden_layers = self.context.hidden_layers
        # Width of the hidden states of a token: the scorer's layers, in order.
        self.num_hidden = len(self.hidden_layers) * self.context.hidden_size
        # The confidences are the estimator's, fitted on the scorer's feature.
        self.use_acceptance_estimator = True

        self.cudagraph_manager: SpeculatorCudaGraphManager | None = None
        self.arange_gpu = torch.arange(
            self.max_num_reqs + 1, dtype=torch.int32, device=device
        )
        self._block_offsets = torch.arange(self.k, dtype=torch.int64, device=device)
        # The drafts of the round, a block per session: what row j is scored on.
        self.block_tokens = torch.zeros(
            self.max_num_tokens, dtype=torch.int64, device=device
        )
        self._unit_temperature = torch.ones(
            self.max_num_reqs, dtype=torch.float32, device=device
        )
        self._context_slot_mappings: torch.Tensor

    # --------------------------------------------------------------- setup

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        spec = self.speculative_config
        scorer_vllm_config = replace(
            self.vllm_config,
            model_config=self.draft_model_config,
            quant_config=None,
            parallel_config=replace(
                spec.draft_parallel_config,
                rank=self.vllm_config.parallel_config.rank,
            ),
        )
        with set_model_tag("scorer"):
            return get_model(vllm_config=scorer_vllm_config, prefix="scorer")

    def set_attn(self, model_state, kv_cache_config, block_tables, *args) -> None:
        super().set_attn(model_state, kv_cache_config, block_tables, *args)
        self._context_slot_mappings = torch.empty(
            block_tables.num_kv_cache_groups,
            self.max_num_tokens,
            dtype=torch.int64,
            device=self.device,
        )
        # The attention layers in model order, and what the context path
        # needs of them.
        self._attn = [layer.self_attn.attn for layer in self.model.model.layers]
        attn = self.model.model.layers[0].self_attn
        self._head_size = attn.head_dim
        self._rotary_emb = attn.rotary_emb
        first = 1 if self.context.has_embed_layer else 0
        self._k_norm = torch.stack(
            [
                layer.self_attn.k_norm.weight.detach()
                for layer in self.model.model.layers[first:]
            ]
        )
        if len(self._attn) != first + len(self.hidden_layers):
            raise ValueError(
                f"{self.path}: {len(self._attn)} layers, but a context path for "
                f"{first + len(self.hidden_layers)}"
            )

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # As for draft decodes: a FULL graph over k tokens per session, or
        # none. Larger rounds than the graphs cover run eagerly.
        mode = (
            CUDAGraphMode.FULL_DECODE_ONLY
            if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            else CUDAGraphMode.NONE
        )
        self.cudagraph_manager = SpeculatorCudaGraphManager(
            self.vllm_config, self.device, mode, decode_query_len=self.k
        )

    def capture(self) -> None:
        assert self.cudagraph_manager is not None
        logger.info("Capturing scorer...")
        self.idx_mapping.zero_()
        self.cudagraph_manager.capture(
            self._score_block,
            self.model_state,
            self.input_buffers,
            self.block_tables,
            self.attn_groups,
            self.kv_cache_config,
            progress_bar_desc="Capturing scorer CUDA graphs",
        )

    def propose(self, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError("a scorer drafts nothing: see score()")

    # ---------------------------------------------------------------- round

    @torch.inference_mode()
    def score(
        self,
        input_batch: InputBatch,
        hidden: torch.Tensor,
        drafts: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
    ) -> torch.Tensor:
        """Acceptance confidences of `drafts`, [num_reqs, k].

        `input_batch` is the step the drafts were made after and `hidden` the
        target's hidden states of its tokens, [num_tokens, num_hidden]. A
        view of a buffer the next round overwrites, in batch order. Nothing
        here waits for the GPU.
        """
        assert self.cudagraph_manager is not None
        b, n, k = input_batch.num_reqs, input_batch.num_tokens, self.k
        self._inject(input_batch, hidden[:n])

        desc, _ = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            b,
            b * k,
            uniform_token_count=k,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
        )
        nr, nt = desc.num_reqs or b, desc.num_tokens
        self._stage_block(input_batch, drafts, num_rejected, last_sampled, nr, nt)

        ib = self.input_buffers
        slot_mappings = self.block_tables.compute_slot_mappings(
            self.idx_mapping[:nr], ib.query_start_loc[: nr + 1], ib.positions[:nt], nt
        )
        attn_metadata = self._build_uniform_attn_metadata(
            num_reqs=b,
            batch_desc=desc,
            num_query_per_req=k,
            # The block ends at most k positions past the step.
            seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound[:b],
            step=k,
        )
        if desc.cg_mode == CUDAGraphMode.FULL:
            self.cudagraph_manager.run_fullgraph(desc)
        else:
            self._score_block(
                nr,
                nt,
                attn_metadata,
                build_slot_mappings_by_layer(slot_mappings, self.kv_cache_config),
                None,
                desc.cg_mode,
            )
        return self.draft_token_confidence_probs[:b]

    def _inject(self, input_batch: InputBatch, hidden: torch.Tensor) -> None:
        """Write the keys and values of the step's tokens, as the target's
        hidden states give them, to the KV cache. Rejected drafts get theirs
        too; the next step of the session writes over them."""
        b, n = input_batch.num_reqs, input_batch.num_tokens
        positions = input_batch.positions[:n]
        key, value = self.context(
            input_batch.input_ids[:n], hidden, self._k_norm, self._head_size
        )
        num_layers = key.shape[1]
        key, _ = self._rotary_emb(positions, key.reshape(n, -1))
        # By layer, each a contiguous [num_tokens, kv heads, head size].
        key = key.view(n, num_layers, -1, self._head_size).transpose(0, 1).contiguous()
        value = (
            value.reshape(n, num_layers, -1, self._head_size)
            .transpose(0, 1)
            .contiguous()
        )
        slot_mappings = build_slot_mappings_by_layer(
            self.block_tables.compute_slot_mappings(
                input_batch.idx_mapping[:b],
                input_batch.query_start_loc[: b + 1],
                positions,
                n,
                out=self._context_slot_mappings,
            ),
            self.kv_cache_config,
        )
        for i, attn in enumerate(self._attn):
            attn.impl.do_kv_cache_update(
                attn,
                key[i],
                value[i],
                attn.kv_cache,
                slot_mappings[attn.layer_name],
            )

    def _stage_block(
        self,
        input_batch: InputBatch,
        drafts: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        nr: int,
        nt: int,
    ) -> None:
        """The pending block of every session, k tokens each, in the input
        buffers, padded to [nr] sessions and [nt] tokens."""
        b, k = input_batch.num_reqs, self.k
        ib = self.input_buffers
        rows = input_batch.idx_mapping[:b]
        self.idx_mapping[:b].copy_(rows)
        # A padded session: no KV slots, no score.
        self.idx_mapping[b:].fill_(-1)

        # A round may draft fewer than k tokens, or none (-1): the rest of
        # the block is padding, whose scores the caller drops.
        if drafts.shape[1] < k:
            drafts = torch.nn.functional.pad(drafts, (0, k - drafts.shape[1]))
        drafts = drafts[:b].clamp(min=0)
        # The last sampled token sits right behind the verified tokens.
        first = (input_batch.seq_lens[:b] - num_rejected[:b]).to(torch.int64)
        positions = first[:, None] + self._block_offsets
        tokens = torch.cat([last_sampled[rows.long()], drafts[:, : k - 1]], dim=1)
        ib.input_ids[: b * k].copy_(tokens.reshape(-1))
        ib.positions[: b * k].copy_(
            positions.clamp_(max=self.max_model_len - 1).reshape(-1)
        )
        ib.seq_lens[:b].copy_((first + k).clamp_(max=self.max_model_len))
        torch.mul(self.arange_gpu[: b + 1], k, out=ib.query_start_loc[: b + 1])
        self.block_tokens[: b * k].copy_(drafts.reshape(-1))

        ib.input_ids[b * k : nt].zero_()
        ib.positions[b * k : nt].zero_()
        ib.seq_lens[b:nr].zero_()
        ib.query_start_loc[b + 1 : nr + 1].fill_(b * k)

    def _score_block(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        num_speculative_steps: int | None = None,
    ) -> None:
        """The block pass, the head and the confidences: what a graph holds."""
        ib = self.input_buffers
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
        ):
            hidden_states = self.model(
                input_ids=ib.input_ids[:num_tokens],
                positions=ib.positions[:num_tokens],
            )
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        logits = self.model.compute_logits(hidden_states)

        assert self.acceptance_estimator is not None
        estimator = self.acceptance_estimator
        # The session row of every block row.
        rows = self.idx_mapping[:num_reqs].repeat_interleave(self.k)
        vocab_size = logits.shape[1]
        num_blocks = triton.cdiv(vocab_size, _VOCAB_BLOCK_SIZE)
        local_max = torch.empty(
            num_tokens, num_blocks, dtype=torch.float32, device=self.device
        )
        local_sumexp = torch.empty_like(local_max)
        _local_max_sumexp_kernel[(num_tokens, num_blocks)](
            local_max,
            local_max.stride(0),
            local_sumexp,
            local_sumexp.stride(0),
            logits,
            logits.stride(0),
            rows,
            rows.stride(0),
            self._unit_temperature,
            num_tokens,
            vocab_size,
            BLOCK_SIZE=_VOCAB_BLOCK_SIZE,
        )
        _score_kernel[(num_tokens,)](
            estimator.features,
            estimator.features.stride(0),
            estimator.predictions,
            estimator.predictions.stride(0),
            self.draft_token_confidence_probs,
            self.draft_token_confidence_probs.stride(0),
            estimator.slope,
            estimator.intercepts,
            logits,
            logits.stride(0),
            self.block_tokens,
            local_max,
            local_max.stride(0),
            local_sumexp,
            local_sumexp.stride(0),
            rows,
            num_tokens,
            num_blocks,
            NUM_SPECULATIVE_STEPS=self.k,
            MAX_LOG_ODDS=_MAX_LOG_ODDS,
            PADDED_VOCAB_NUM_BLOCKS=triton.next_power_of_2(num_blocks),
        )
