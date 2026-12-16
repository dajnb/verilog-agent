"""Optional CPU encoder and local Qdrant storage. Only rag-init may download files."""

import hashlib
import json
import os
import shutil
import sys
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
FILES = {
    "model.onnx": "f84251230831afb359ab26d9fd37d5936d4d9bb5d1d5410e66442f630f24435b",
    "model.onnx_data": "1eebfb28493f67bba03ce0ef64bfdc7fc5a3bd9d7493f818bb1d78cd798416b4",
    "Constant_7_attr__value": "cdf16f72c5d07b36484056e601ed9687f78477e5d85cee85a34f2406b7fb5906",
    "tokenizer.json": "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790",
}
DIM = 1024
INSTALL = "Install local retrieval dependencies with pip install -e '.[rag]'"


def paths():
    home = Path(os.getenv("VERILOG_AGENT_RAG_HOME", ".")).resolve()
    return home / "models/bge-m3", home / "data/qdrant"


def ensure_model(folder, offline):
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = folder / name
        if path.exists():
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == expected:
                    continue
        if offline:
            raise ValueError(f"Missing or invalid BGE-M3 file: {path}")
        url = f"https://huggingface.co/BAAI/bge-m3/resolve/{REVISION}/onnx/{name}"
        print(f"Downloading BGE-M3 {name}...", file=sys.stderr)
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            with urlopen(url, timeout=120) as src, temp.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 1024)
            with temp.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"SHA-256 mismatch for {name}")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def encoder(folder):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    ort.disable_telemetry_events()
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    session = ort.InferenceSession(
        str(folder / "model.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return tokenizer, session


def embed(folder, texts):
    import numpy as np

    try:
        tokenizer, session = encoder(folder)
        batch = tokenizer.encode_batch(texts)
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    except Exception as exc:
        raise RuntimeError(
            "Cannot load BGE-M3. Check model files with rag-init"
        ) from exc
    inputs = {
        "input_ids": np.asarray([x.ids for x in batch], dtype=np.int64),
        "attention_mask": np.asarray([x.attention_mask for x in batch], dtype=np.int64),
    }
    try:
        vectors = session.run(["sentence_embedding"], inputs)[0]
    except Exception as exc:
        raise RuntimeError(f"Local BGE-M3 inference failed: {exc}") from exc
    if vectors.shape != (len(texts), DIM) or not np.isfinite(vectors).all():
        raise ValueError("Unexpected BGE-M3 embedding output")
    return vectors.tolist()


def document(row):
    fields = (
        row["topic"],
        row["pattern"].replace("_", " "),
        row["description"],
        *row["tags"],
    )
    return " ".join(fields)


def collection(groups):
    # Include order because Qdrant point IDs below are offsets into the local corpus.
    digest = hashlib.sha256(REVISION.encode())
    for group in groups:
        digest.update(document(group[0]).encode())
        digest.update(json.dumps(group, sort_keys=True).encode())
    return "rtl_" + digest.hexdigest()[:20]


def initialize(groups, offline=False):
    try:
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
        from qdrant_client import QdrantClient, models
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc

    folder, db = paths()
    ensure_model(folder, offline)
    name = collection(groups)
    count = sum(map(len, groups))
    with closing(QdrantClient(path=str(db))) as client:
        if not client.collection_exists(name):
            client.create_collection(
                name,
                vectors_config=models.VectorParams(
                    size=DIM, distance=models.Distance.COSINE
                ),
            )
        existing = client.count(name, exact=True).count
        if existing != count:
            print(
                f"Encoding {len(groups)} behaviors for {count} Qdrant points...",
                file=sys.stderr,
            )
            # All reset variants share the same behavior. Encode once, retain every record.
            offset = 0
            for start in range(0, len(groups), 8):
                batch = groups[start : start + 8]
                vectors = embed(folder, [document(g[0]) for g in batch])
                points = []
                for group, vector in zip(batch, vectors, strict=True):
                    for row in group:
                        payload = {
                            k: row[k]
                            for k in (
                                "id",
                                "topic",
                                "pattern",
                                "edge",
                                "reset_type",
                                "active_level",
                            )
                        }
                        points.append(
                            models.PointStruct(
                                id=offset, vector=vector, payload=payload
                            )
                        )
                        offset += 1
                client.upsert(name, points=points, wait=True)
            if client.count(name, exact=True).count != count:
                raise RuntimeError("Incomplete Qdrant collection")
    return {
        "collection": name,
        "points": count,
        "behaviors": len(groups),
        "dimension": DIM,
        "reused": existing == count,
        "model": str(folder),
        "database": str(db),
    }


def retrieve(query, groups, eligible, *, strict):
    """Query compatible point IDs only. No client lock held during encoding."""
    folder, db = paths()
    if not (db / "meta.json").is_file() or not all(
        (folder / f).is_file() for f in FILES
    ):
        if strict:
            raise RuntimeError(
                "Local RAG is not initialized. Run verilog-agent rag-init"
            )
        return None
    try:
        from qdrant_client import QdrantClient, models

        name = collection(groups)
        vector = embed(folder, [query])[0]
        with closing(QdrantClient(path=str(db))) as client:
            if not client.collection_exists(name) or client.count(
                name, exact=True
            ).count != sum(map(len, groups)):
                raise RuntimeError(
                    "Missing or stale RTL index. Run verilog-agent rag-init"
                )
            hits = client.query_points(
                name,
                query=vector,
                limit=10,
                with_payload=False,
                query_filter=models.Filter(
                    must=[models.HasIdCondition(has_id=list(eligible))]
                ),
            ).points
            return {hit.id: float(hit.score) for hit in hits}
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
