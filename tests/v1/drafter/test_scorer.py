# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest
import torch
from safetensors.torch import save_file

from vllm.v1.drafter.client import DrafterClient
from vllm.v1.drafter.protocol import DrafterInfo
from vllm.v1.drafter.scorer import ContextPath

H, KV, HEAD, VOCAB, EPS = 16, 8, 4, 11, 1e-6


def rms_norm(x, weight):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * weight


def make_checkpoint(path, hidden_layers, embed_table):
    g = torch.Generator().manual_seed(0)
    weights = {
        "norm.weight": torch.rand(len(hidden_layers), H, generator=g) + 0.5,
        "k_proj.weight": torch.randn(len(hidden_layers), KV, H, generator=g),
        "v_proj.weight": torch.randn(len(hidden_layers), KV, H, generator=g),
    }
    if embed_table:
        weights["embed_key"] = torch.randn(VOCAB, KV, generator=g)
        weights["embed_value"] = torch.randn(VOCAB, KV, generator=g)
    (path / "context").mkdir()
    save_file(weights, str(path / "context" / "context.safetensors"))
    config = {
        "hidden_layers": hidden_layers,
        "target_hidden_size": H,
        "embed_table": embed_table,
    }
    (path / "scorer_config.json").write_text(json.dumps(config))
    return weights


@pytest.mark.parametrize("embed_table", [True, False])
def test_context_path_is_the_layers_one_by_one(tmp_path, embed_table):
    layers = [3, 4, 9]
    weights = make_checkpoint(tmp_path, layers, embed_table)
    context = ContextPath(str(tmp_path), EPS, torch.float32)
    n = 5
    input_ids = torch.tensor([1, 0, 10, 3, 3], dtype=torch.int32)
    hidden = torch.randn(n, len(layers) * H)
    k_norm = torch.rand(len(layers), HEAD) + 0.5

    key, value = context(input_ids, hidden, k_norm, HEAD)

    first = 1 if embed_table else 0
    assert key.shape == value.shape == (n, first + len(layers), KV)
    if embed_table:
        assert torch.equal(key[:, 0], weights["embed_key"][input_ids.long()])
        assert torch.equal(value[:, 0], weights["embed_value"][input_ids.long()])
    for i in range(len(layers)):
        x = rms_norm(hidden[:, i * H : (i + 1) * H], weights["norm.weight"][i])
        k = (x @ weights["k_proj.weight"][i].T).view(n, -1, HEAD)
        k = rms_norm(k, k_norm[i]).flatten(1)
        v = x @ weights["v_proj.weight"][i].T
        torch.testing.assert_close(key[:, first + i], k, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(value[:, first + i], v, rtol=1e-4, atol=1e-5)


def make_info(hidden_layers, scorer_hidden_layers=()):
    return DrafterInfo(
        method="eagle3",
        model="head",
        target_model="target",
        num_speculative_tokens=3,
        hidden_layers=hidden_layers,
        adaptive_verification=False,
        scorer="scorer" if scorer_hidden_layers else "",
        scorer_hidden_layers=scorer_hidden_layers,
    )


@pytest.mark.parametrize(
    "drafter, scorer, sent",
    [
        # The scorer's layers follow the drafter's, a shared one twice.
        ((2, 18, 33), (22, 33), (2, 18, 33, 22, 33)),
        # The drafter leaves its layers to the target.
        ((), (22, 23), (1, 5, 9, 22, 23)),
        # A draft model reads none.
        (None, (22, 23), (22, 23)),
        ((), (), (1, 5, 9)),
        (None, (), ()),
    ],
)
def test_client_sends_the_drafters_layers_then_the_scorers(drafter, scorer, sent):
    client = DrafterClient("host:7700", torch.device("cpu"))
    client.info = make_info(drafter, scorer)

    assert client.use_hidden_layers((9, 1, 5)) == sent
    assert client.info.reads_hidden_states == bool(sent)
