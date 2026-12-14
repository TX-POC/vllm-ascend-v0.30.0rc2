# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the single-API DP audit tool."""

import asyncio
import json
import sys
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import p_dp_audit as audit


def make_client():
    class Client:
        def __init__(self):
            self.core_engines = [bytes([i]) for i in range(4)]
            self.engine_ranks_managed = list(range(4))
            self.eng_start_index = 0
            self.lb_engines = [[0, 0, 0.32] for _ in range(4)]
            self.engine_inflight = Counter()
            self.reqs_in_flight = {}

        def get_core_engine_for_request(self, request):
            idx = request.data_parallel_rank
            if idx is None:
                idx = self.eng_start_index
                self.eng_start_index = (idx + 1) % len(self.core_engines)
            engine = self.core_engines[idx]
            self.reqs_in_flight[request.request_id] = engine
            self.engine_inflight[engine] += 1
            return engine

        @staticmethod
        async def process_engine_outputs(client, outputs):
            for rid in outputs.finished_requests:
                if (engine := client.reqs_in_flight.pop(rid, None)) is not None:
                    client.engine_inflight[engine] -= 1
            return outputs

    audit.install(Client)
    return Client()


def test_balanced_picks_with_unbalanced_completions(capsys, tmp_path):
    client = make_client()
    for i in range(100):
        req = SimpleNamespace(request_id=f"private-{i}", data_parallel_rank=None, prompt_token_ids=range(130000))
        assert client.get_core_engine_for_request(req) == client.core_engines[i % 4]
    completed = [25, 25, 20, 19]
    batch = SimpleNamespace(finished_requests={f"private-{i}" for i in range(100) if i // 4 < completed[i % 4]})
    assert asyncio.run(client.process_engine_outputs(client, batch)) is batch
    assert [client.engine_inflight[e] for e in client.core_engines] == [0, 0, 5, 6]
    log = capsys.readouterr().err
    assert "private-" not in log
    assert json.loads(log.splitlines()[0].split(audit.MARK)[1])["inflight"] == [0] * 4
    path = tmp_path / "p.log"
    path.write_text(log, encoding="utf-8")
    audit.report(path)
    lines = capsys.readouterr().out.splitlines()
    for i, done in enumerate(completed):
        assert lines[i + 1].split() == [str(i), "25", "25.0", "25", "0", str(done), str(25 - done), "3250000"]
    batch = SimpleNamespace(finished_requests=set(client.reqs_in_flight))
    asyncio.run(client.process_engine_outputs(client, batch))
    path.write_text(log + capsys.readouterr().err, encoding="utf-8")
    audit.report(path)
    assert "partial log" not in capsys.readouterr().out


def test_pinned_request_and_incomplete_log(tmp_path, capsys):
    client = make_client()
    req = SimpleNamespace(request_id="test", data_parallel_rank=3, prompt_token_ids=None)
    assert client.get_core_engine_for_request(req) == client.core_engines[3]
    asyncio.run(client.process_engine_outputs(client, SimpleNamespace(finished_requests={"unknown"})))
    log = tmp_path / "p.log"
    log.write_text(capsys.readouterr().err + audit.MARK + "{", encoding="utf-8")
    audit.report(log)
    result = capsys.readouterr().out
    assert "Unmapped finishes=1, probe errors=1" in result
    assert result.splitlines()[4].split() == ["3", "1", "100.0", "1", "1", "0", "1", "-"]
    with log.open("a", encoding="utf-8") as stream:
        stream.write("\n" + audit.MARK + '{"event":"start","pid":-1}\n')
    with pytest.raises(ValueError, match="one API"):
        audit.report(log)


def test_cli_forwards_serve_arguments(monkeypatch):
    entrypoint = Mock(return_value=17)
    for module in ("vllm", "vllm.entrypoints", "vllm.entrypoints.cli", "vllm.v1", "vllm.v1.engine"):
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(__version__="test"))
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.main", SimpleNamespace(main=entrypoint))
    monkeypatch.setitem(
        sys.modules, "vllm.v1.engine.core_client", SimpleNamespace(DPLBAsyncMPClient=type(make_client()))
    )
    monkeypatch.setattr(sys, "argv", ["p_dp_audit.py", "serve", "model", "--api-server-count", "1"])
    assert audit.main() == 17
    entrypoint.assert_called_once_with()
    assert sys.argv == ["vllm", "serve", "model", "--api-server-count", "1"]


def test_metric_sources_and_multiple_finish_reasons(tmp_path, capsys, monkeypatch):
    def snapshot(name, n):
        path = tmp_path / name
        path.write_text(
            f'vllm:request_success_total{{engine="0",model_name="glm",finished_reason="length"}} {n}\n'
            f'vllm:request_success_total{{engine="0",model_name="glm",finished_reason="stop"}} {n}\n'
            f'vllm:prompt_tokens_total{{engine="0",model_name="glm"}} {100 * n}\n'
            f'vllm:prompt_tokens_by_source_total{{engine="0",model_name="glm",source="local_compute"}} {8 * n}\n'
            f'vllm:prompt_tokens_by_source_total{{engine="0",model_name="glm",source="local_cache_hit"}} {92 * n}\n'
            'vllm:num_requests_running{engine="0",model_name="glm"} 0\n'
            'vllm:num_requests_waiting{engine="0",model_name="glm"} 0\n',
            encoding="utf-8",
        )
        return path

    before, after = snapshot("before", 1), snapshot("after", 3)
    monkeypatch.setattr(sys, "argv", ["p_dp_audit.py", "metrics", str(before), str(after)])
    audit.main()
    assert "glm\t0\t4\t200\t16\t0/0\t0/0" in capsys.readouterr().out
    with pytest.raises(ValueError, match="decreased"):
        audit.compare(audit.read_prom(after), audit.read_prom(before))
    with pytest.raises(ValueError, match="engine labels"):
        audit.compare(audit.read_prom(after), {})
    with after.open("a", encoding="utf-8") as stream:
        stream.write('vllm:num_requests_running{engine="0",model_name="glm"} 1\n')
    with pytest.raises(ValueError, match="Ambiguous"):
        audit.read_prom(after)
