# SPDX-License-Identifier: Apache-2.0
"""Load the production SFA selection block without constructing a model."""

import ast
from pathlib import Path


def load_sfa_selection(torch, attention_state):
    path = Path(__file__).resolve().parents[1] / "vllm_ascend/attention/sfa_v1.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendSFAImpl")
    forward = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    start = next(
        i
        for i, node in enumerate(forward.body)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "has_local_query" for t in node.targets)
    )
    end = next(
        i
        for i in range(start, len(forward.body))
        if isinstance(forward.body[i], ast.If) and ast.unparse(forward.body[i].test) == "self.runtime_has_indexer"
    )
    selection = ast.parse(
        "def _select_topk_indices(self, hidden_states, q_c, k_hidden_states, "
        "indexer_attn_metadata, attn_metadata, parallel_context): pass"
    ).body[0]
    selection.body = forward.body[start : end + 1] + [ast.Return(value=ast.Name(id="topk_indices", ctx=ast.Load()))]
    names = {
        "skip_topk",
        "runtime_has_indexer",
        "_prepare_indexer_metadata",
        "_get_indexcache_topk_indices",
        "_update_indexcache_topk_indices",
    }
    cls.bases = []
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names] + [selection]
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    namespace = {"torch": torch, "AscendAttentionState": attention_state}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["AscendSFAImpl"]
