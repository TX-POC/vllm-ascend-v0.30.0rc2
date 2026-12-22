# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/test_model_curl.sh"


@pytest.mark.parametrize("bad", [False, True])
def test_concurrent_codes(tmp_path, bad):
    ranks = []
    barrier = threading.Barrier(4, timeout=5)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            prompt = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"][0]["content"]
            rank = self.headers["X-data-parallel-rank"]
            ranks.append(rank)
            if rank:
                barrier.wait()
            code = prompt.partition("验证码是")[2][:6]
            answer = code if code and not (bad and rank == "1") else "text"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": answer}}]}).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        env = dict(os.environ, DSA_BASE_URL=f"http://127.0.0.1:{server.server_port}", DSA_OUTPUT_DIR=str(tmp_path))
        try:
            result = subprocess.run(
                ["bash", SCRIPT, "long", "--level", "2", "--data-parallel-size", "2", "--check-code"],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            assert result.returncode == int(bad)
            assert ("PASS 2/4" if bad else "PASS 4/4") in result.stdout
            assert sorted(ranks) == ["0", "0", "1", "1"]
            assert len({p.read_text() for p in tmp_path.glob("long_*_request.json")}) == 4
            assert len(list(tmp_path.glob("long_*_response.json"))) == 4
            subprocess.run(["bash", SCRIPT, "short"], env=env, check=True, timeout=10)
            assert (tmp_path / "short_response.json").exists()
            assert subprocess.run(["bash", SCRIPT, "--level", "0"], env=env, timeout=10).returncode == 2
        finally:
            server.shutdown()
            thread.join()
