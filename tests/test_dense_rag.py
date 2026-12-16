import hashlib
import json
from io import BytesIO

import pytest
from typer.testing import CliRunner

from verilog_agent import dense_rag
from verilog_agent.cli import app
from verilog_agent.rtl_rag import index, search


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("VERILOG_AGENT_RAG_HOME", str(tmp_path))
    monkeypatch.delenv("VERILOG_AGENT_RAG_MODE", raising=False)


def test_missing_index_is_offline(monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("unexpected download")

    monkeypatch.setattr(dense_rag, "urlopen", no_network)
    assert search("UART") == search("UART", mode="sparse")
    result = CliRunner().invoke(app, ["rag", "UART", "--mode", "hybrid"])
    assert result.exit_code == 1 and "rag-init" in result.output
    assert CliRunner().invoke(app, ["rag-init", "--offline"]).exit_code == 1
    with pytest.raises(ValueError):
        search("UART", mode="typo")


def test_checked_download(monkeypatch):
    folder, _ = dense_rag.paths()
    monkeypatch.setattr(
        dense_rag, "FILES", {"model": hashlib.sha256(b"model").hexdigest()}
    )
    monkeypatch.setattr(dense_rag, "urlopen", lambda *a, **kw: BytesIO(b"truncated"))
    with pytest.raises(ValueError, match="SHA-256"):
        dense_rag.ensure_model(folder, False)
    assert not list(folder.iterdir())
    monkeypatch.setattr(dense_rag, "urlopen", lambda *a, **kw: BytesIO(b"model"))
    dense_rag.ensure_model(folder, False)
    dense_rag.ensure_model(folder, True)
    assert (folder / "model").read_bytes() == b"model"


def test_real_qdrant_local(monkeypatch):
    pytest.importorskip("qdrant_client")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    from qdrant_client import QdrantClient

    groups = index()[0]
    monkeypatch.setattr(dense_rag, "FILES", {})
    monkeypatch.setattr(dense_rag, "DIM", 2)
    calls = []

    def encode(folder, texts):
        calls.extend(texts)
        return [
            [1.0, 0.0] if "load up" in t or "advance" in t else [0.0, 1.0]
            for t in texts
        ]

    monkeypatch.setattr(dense_rag, "embed", encode)
    first = dense_rag.initialize(groups, offline=True)
    assert first["points"] == 500 and len(calls) == 125
    assert dense_rag.initialize(groups, offline=True)["reused"]
    assert len(calls) == 125
    # A paraphrase with no lexical match must still reach vector retrieval.
    query = "advance every cycle, asynchronous active-high reset"
    assert not search(query, mode="sparse")
    assert len(calls) == 125
    hit = search(query)[0]
    assert hit["id"] == "counter.load_up.ah" and hit["backend"] == "hybrid"
    assert hit["dense_score"] == pytest.approx(1.0) and hit["sparse_score"] == 0
    result = CliRunner().invoke(app, ["rag", query, "--mode", "dense", "--limit", "1"])
    assert json.loads(result.stdout)[0]["id"] == hit["id"]
    hits = search("advance loadable up counter", mode="hybrid")
    assert hits[0]["dense_score"] and hits[0]["sparse_score"]
    assert len({h["id"].rsplit(".", 1)[0] for h in hits}) == len(hits)
    # A stale or interrupted collection cannot silently yield incorrect RTL.
    client = QdrantClient(path=first["database"])
    try:
        client.delete(first["collection"], points_selector=[0])
    finally:
        client.close()
    with pytest.raises(RuntimeError, match="stale"):
        search("counter", mode="hybrid")
    with pytest.warns(RuntimeWarning, match="sparse"):
        assert search("counter")[0]["backend"] == "sparse"
    assert not dense_rag.initialize(groups, offline=True)["reused"]
