"""Offline, bilingual RTL retrieval. Index behavior once, then choose a reset variant."""

import json
import os
import re
import warnings
from collections import defaultdict
from functools import lru_cache
from math import sqrt
from pathlib import Path

from rank_bm25 import BM25Plus

from .dense_rag import retrieve
from .models import Spec

LIBRARY = Path(__file__).with_name("knowledge") / "rtl.jsonl"
ALIASES = {
    "register": "register registers 寄存器 pio",
    "memory": "memory ram rom sram sdram ddr2 存储器 存储体",
    "shift": "shift shifter piso sipo 移位 移位寄存器 并串 串并 scan",
    "counter": "counter counters 计数器",
    "fsm": "fsm mealy moore sequencer 状态机 米利 摩尔",
    "crc": "crc crc32 crc16 crc8 循环冗余",
    "timer": "timer watchdog timebase timing 定时器 计时器 看门狗",
    "dsp": "dsp fft fir cordic decimation sinc demodulator adpcm audio 滤波 蝶形",
    "arithmetic": "arithmetic multiplier multiply accumulator polynomial log2 乘法 乘法器 乘积 累加 累加器 饱和 relu",
    "stream": "stream streaming packet handshake ready valid backpressure 反压 握手 数据流",
    "fifo": "fifo queue 队列 水位 写指针 读指针",
    "bus": "bus bridge burst arbiter axi crossbar wishbone avalon 总线 突发 仲裁",
    "serial": "uart transceiver spi i2c serial 串口 串行 波特率",
    "signal": "sensor debouncer synchronizer debounce 消抖 同步器 边沿检测",
    "irq": "irq interrupt interrupts 中断",
    "cpu": "cpu rv32i alu cache processor tlb 指令 处理器",
    "video": "vga raster pixel sprite 显示 像素 行同步",
    "coding": "encoder coding bcd hamming rng lfsr 编码 汉明码",
    "control": "debug wrapper isolation stub 调试 隔离",
    "float": "fpu float floating 浮点 规格化",
}
STOP = {
    "a",
    "an",
    "the",
    "to",
    "for",
    "of",
    "with",
    "in",
    "on",
    "and",
    "or",
    "if",
    "this",
    "is",
    "as",
    "at",
    "by",
    "it",
    "be",
    "from",
    "when",
    "that",
}


def terms(text, lexicon):
    """Use whole Chinese tags so a shared character cannot change signedness."""
    words = set(re.findall(r"[a-z][a-z0-9]*", text.lower())) - STOP
    if any(re.fullmatch(r"fft[0-9]+", w) for w in words):
        words.add("fft")
    return words | set(lexicon.findall(text))


@lru_cache(maxsize=1)
def index():
    variants = defaultdict(list)
    vocabulary = set(" ".join(ALIASES.values()).split())
    for line in LIBRARY.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        variants[record["topic"], record["pattern"]].append(record)
        vocabulary.update(record["tags"])
    chinese = sorted(
        (w for w in vocabulary if not w.isascii()), key=lambda w: (-len(w), w)
    )
    lexicon = re.compile("|".join(map(re.escape, chinese)))
    groups = list(variants.values())
    docs, labels = [], []
    for group in groups:
        row = group[0]
        tags = terms(" ".join([row["pattern"], *row["tags"]]), lexicon)
        labels.append(tags)
        docs.append(sorted(tags | terms(row["description"], lexicon) | {row["topic"]}))
    aliases = {k: terms(v, lexicon) for k, v in ALIASES.items()}
    return groups, labels, BM25Plus(docs, delta=0), aliases, lexicon


def constraints(text, spec):
    timing = spec.ir.timing if spec and spec.ir else None
    result = {}
    if timing:
        for key in ("edge", "reset_type", "active_level"):
            value = getattr(timing, key).value
            if value:
                result[key] = value
    # Text fallback for the CLI and unspecified IR fields. Don't confuse reset edges with clocks.
    text = text.lower()
    for key, options in {
        "reset_type": {
            "asynchronous": r"异步(?:高|低|电平|有效|的|\s){0,6}复位|\basync(?:hronous(?:ly)?)?\b(?:\s+active[ -](?:high|low))?[ ,\-]+reset",
            "synchronous": r"同步(?:高|低|电平|有效|的|\s){0,6}复位|\bsync(?:hronous(?:ly)?)?\b(?:\s+active[ -](?:high|low))?[ ,\-]+reset",
        },
        "active_level": {
            "low": r"低(?:电平)?有效.{0,4}复位|复位.{0,8}低(?:电平)?有效|active[ -]low.{0,20}reset|reset.{0,16}active[ -]low",
            "high": r"高(?:电平)?有效.{0,4}复位|复位.{0,8}高(?:电平)?有效|active[ -]high.{0,20}reset|reset.{0,16}active[ -]high",
        },
        "edge": {
            "negedge": r"negedge\s+clk|falling edge of (?:the )?clock|(?:时钟|clk)下降沿"
        },
    }.items():
        matches = [value for value, rx in options.items() if re.search(rx, text)]
        if len(matches) > 1 and key not in result:
            return None
        if len(matches) == 1:
            result.setdefault(key, matches[0])
    return result


def search(
    query: str, spec: Spec | None = None, limit: int = 3, *, mode: str | None = None
):
    """Rank distinct behaviors by BM25, IDF-weighted tag cosine and topic evidence."""
    mode = mode or os.getenv("VERILOG_AGENT_RAG_MODE", "auto")
    if mode not in {"auto", "sparse", "dense", "hybrid"}:
        raise ValueError("Expected auto, sparse, dense or hybrid")
    if not query.strip() or limit <= 0 or (spec and spec.timing == "combinational"):
        return []
    if re.search(
        r"无复位|无需复位|纯组合|\b(?:no|without) (?:a )?reset\b(?! on )|purely combinational",
        query.lower(),
    ):
        return []
    required = constraints(query, spec)
    if required is None:
        return []
    groups, labels, bm25, aliases, lexicon = index()
    words = terms(query, lexicon)
    topics = {k for k, v in aliases.items() if words & v}
    tokens = sorted((words | topics) & bm25.idf.keys())
    if not tokens and mode == "sparse":
        return []
    scores = bm25.get_scores(tokens)
    peak = max(scores) or 1
    weights = bm25.idf

    def norm(items):
        return sqrt(sum(weights[w] ** 2 for w in sorted(items))) or 1

    query_norm = norm(tokens)
    candidates = {}
    sparse = {}
    preferred = {
        "register": "enabled",
        "fifo": "occupancy",
        "counter": "load_up",
        "timer": "period",
        "stream": "elastic",
        "signal": "sync",
    }
    broad = len(topics) == 1 and not (set(tokens) - topics)
    sign = spec.signedness if spec else None
    if sign not in ("signed", "unsigned"):
        sign = "signed" if words & {"signed", "有符号"} else None
        if words & {"unsigned", "无符号"}:
            sign = "unsigned" if sign is None else None
    offset = 0
    for group, tags, raw in zip(groups, labels, scores):
        start = offset
        offset += len(group)
        topic = group[0]["topic"]
        shared = words & tags
        if sign == "unsigned" and "signed" in tags:
            continue
        if sign == "signed" and "unsigned" in tags:
            continue
        row = next(
            (r for r in group if all(r[k] == v for k, v in required.items())), None
        )
        if not row:
            continue
        point_id = start + group.index(row)
        candidates[point_id] = (row, sorted(shared | (words & aliases[topic])))
        if topic not in topics and (
            not shared or max(weights[w] for w in shared) < 3.5
        ):
            continue
        cosine = sum(weights[w] ** 2 for w in sorted(shared)) / (
            query_norm * norm(tags)
        )
        score = 0.45 * raw / peak + 0.30 * cosine + 0.25 * (topic in topics)
        if topic in topics and preferred.get(topic) == row["pattern"]:
            score += (0.60 if broad else 0.10) * (1 - score)
        if score >= 0.28:
            sparse[point_id] = round(float(score), 4)

    if not candidates:
        return []
    dense = None
    if mode != "sparse":
        try:
            dense = retrieve(query, groups, candidates, strict=mode != "auto")
        except (RuntimeError, OSError, ValueError) as exc:
            if mode != "auto":
                raise
            warnings.warn(
                f"Using sparse RTL retrieval: {exc}", RuntimeWarning, stacklevel=2
            )
    backend = "sparse" if dense is None else ("dense" if mode == "dense" else "hybrid")
    hits = []
    for key, (row, matched) in candidates.items():
        lexical = sparse.get(key, 0.0)
        semantic = (dense or {}).get(key)
        if backend == "dense":
            if semantic is None:
                continue
            score = semantic
        elif backend == "hybrid":
            # Keep the lexical ranking stable on exact matches. Allow semantic-only recall.
            if not lexical and (semantic is None or semantic < 0.50):
                continue
            score = 0.65 * lexical + 0.35 * (semantic or 0.0)
        elif lexical:
            score = lexical
        else:
            continue
        hits.append(
            {
                "id": row["id"],
                "score": round(score, 4),
                "matched": matched,
                "backend": backend,
                "sparse_score": lexical,
                "dense_score": round(semantic, 4) if semantic is not None else None,
                "description": row["description"],
                "rtl": row["rtl"],
            }
        )
    ranked = sorted(hits, key=lambda h: -h["score"])
    # Reserve room for a second function (e.g. FIFO buffering in a UART).
    if backend != "dense" and limit > 1 and ranked:
        first = ranked[0]["id"].split(".")[0]
        for i, hit in enumerate(ranked[1:], 1):
            other = hit["id"].split(".")[0]
            if (
                other != first
                and other in topics
                and hit["score"] >= ranked[0]["score"] * 0.4
            ):
                ranked.insert(min(i, limit - 1), ranked.pop(i))
                break
    return ranked[:limit]
