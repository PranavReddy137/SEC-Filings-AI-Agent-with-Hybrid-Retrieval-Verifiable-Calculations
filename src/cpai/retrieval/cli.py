"""Offline chunk, embed, stage, activate and search entry points."""

import argparse
import json
import resource
import time
from collections import Counter, defaultdict
from dataclasses import fields

from pydantic import ValidationError

from cpai.data.models import DataError
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecSnapshot, SecStore

from . import postgres
from .chunks import Chunk
from .lexical import lexical_query
from .model import BgeEncoder, BgeTokenizer
from .reranker import MiniLM
from .search import LANE_DEPTH, normalize_query, rank, rerank
from .store import ChunkStore, Vectors, evidence_batch


def add_arguments(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="retrieval_action", required=True)
    chunk = actions.add_parser("chunk", help="stage immutable filing chunks offline")
    chunk.add_argument("--strategy", choices=("section-table", "fixed"), default="section-table")
    chunk.add_argument("--accession", action="append")
    chunk.add_argument("--snapshot", required=True)
    chunk.add_argument("--max-seconds", type=int, default=1700)
    embed = actions.add_parser(
        "embed", help="generate local embeddings for a sealed chunk manifest"
    )
    embed.add_argument("--manifest", required=True)
    embed.add_argument("--batch", type=int, default=8)
    embed.add_argument("--max-seconds", type=int, default=1700)
    embed.add_argument("--limit-documents", type=int)
    stage = actions.add_parser("stage", help="stage chunks and vectors in project PostgreSQL")
    stage.add_argument("--manifest", required=True)
    stage.add_argument("--profile", required=True)
    stage.add_argument("--limit-documents", type=int)
    activate = actions.add_parser("activate", help="activate a complete PostgreSQL generation")
    activate.add_argument("--generation", required=True)
    query = actions.add_parser("search", help="search the active filing retrieval generation")
    query.add_argument("--text", required=True)
    query.add_argument("--mode", choices=("dense", "lexical", "hybrid", "rerank"), default="dense")
    query.add_argument(
        "--lexical-query",
        choices=("strict", "or", "focus"),
        default="strict",
        help="select an experimental lexical formulation for lexical, hybrid or rerank",
    )
    query.add_argument("--cik")
    query.add_argument("--ticker")
    query.add_argument("--accession")
    query.add_argument("--form", choices=("10-K", "10-Q", "10-K/A", "10-Q/A"))
    query.add_argument("--fy", type=int)
    query.add_argument("--fp", choices=("FY", "Q1", "Q2", "Q3", "Q4", "YTD"))
    query.add_argument("--as-of")
    query.add_argument("--include-amendments", action="store_true")
    query.add_argument("--hnsw", action="store_true")
    query.add_argument("--evidence", action="store_true")
    query.add_argument("--top", type=int, default=10)
    for action in (embed, query):
        action.add_argument("--backend", choices=("cpu", "coreml"), default="cpu")
        action.add_argument("--threads", type=int, default=4)


def _percentile(histogram: Counter[int], percentile: float) -> int:
    target = sum(histogram.values()) * percentile
    running = 0
    for length, count in sorted(histogram.items()):
        running += count
        if running >= target:
            return length
    raise DataError("retrieval_empty_token_histogram")


def _deadline(args: argparse.Namespace, start: float) -> None:
    if args.max_seconds <= 0 or time.perf_counter() - start >= args.max_seconds:
        raise DataError("retrieval_work_deadline_exceeded")


def _chunk(
    args: argparse.Namespace,
    chunks: ChunkStore,
    sec: SecStore,
    snapshot: SecSnapshot,
) -> dict[str, object]:
    expected = args.snapshot
    if snapshot.id != expected:
        raise DataError("retrieval_active_corpus_mismatch")
    start = time.perf_counter()
    _deadline(args, start)
    tok = BgeTokenizer()
    hist: Counter[int] = Counter()
    stats: Counter[str] = Counter()
    receipts = []
    reused = 0
    for receipt, contents, cached in chunks.stage(
        sec,
        snapshot,
        args.strategy,
        tok,
        accessions=frozenset(args.accession) if args.accession else None,
    ):
        reused += int(cached)
        receipts.append(receipt)
        stats.update(contents.statistics)
        hist.update(c.tokens for c in contents.chunks)
        _deadline(args, start)
    manifest = None if args.accession else chunks.seal(snapshot, args.strategy, tok, receipts)
    return {
        "corpus": expected,
        "manifest": manifest.id if manifest else None,
        "strategy": args.strategy,
        "documents": len(receipts),
        "reused_documents": reused,
        "chunks": sum(hist.values()),
        "statistics": stats,
        "token_lengths": {
            "min": min(hist),
            "p50": _percentile(hist, 0.50),
            "p95": _percentile(hist, 0.95),
            "max": max(hist),
            "mean": sum(k * v for k, v in hist.items()) / sum(hist.values()),
        },
        "histogram": dict(sorted(hist.items())),
        "seconds": time.perf_counter() - start,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def _embed(args: argparse.Namespace, chunks: ChunkStore) -> dict[str, object]:
    start = time.perf_counter()
    _deadline(args, start)
    manifest = chunks.manifest(args.manifest)
    encoder = BgeEncoder(backend=args.backend, threads=args.threads)
    if manifest.tokenizer != encoder.tokenizer.fingerprint:
        raise DataError("retrieval_embedding_tokenizer_mismatch")
    init_seconds = time.perf_counter() - start
    vectors = Vectors()

    def before_batch() -> None:
        _deadline(args, start)

    generated = reused = 0
    for receipt in manifest.documents[: args.limit_documents]:
        made, found = vectors.fill(
            encoder,
            chunks.load(receipt).chunks,
            args.batch,
            before_batch=before_batch,
        )
        generated += made
        reused += found
        _deadline(args, start)
    seconds = time.perf_counter() - start
    return {
        "manifest": manifest.id,
        "profile": encoder.profile,
        "generated": generated,
        "reused": reused,
        "mapped": generated + reused,
        "missing": sum(r.count for r in manifest.documents) - generated - reused,
        "init_seconds": init_seconds,
        "seconds": seconds,
        "batch": args.batch,
        "backend": args.backend,
        "threads": args.threads,
        "new_vectors_per_second": generated / seconds,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "vector_cache_bytes": vectors.path.stat().st_size,
    }


def _search(args: argparse.Namespace, sec: SecStore) -> dict[str, object]:
    text = normalize_query(args.text)
    if not 1 <= args.top <= LANE_DEPTH:
        raise DataError("retrieval_invalid_top")
    filters = postgres.Filters.model_validate_json(
        json.dumps(
            {
                k: getattr(args, k)
                for k in (
                    "cik",
                    "ticker",
                    "accession",
                    "form",
                    "fy",
                    "fp",
                    "as_of",
                    "include_amendments",
                )
            }
        )
    )
    snapshot = sec.active()
    generation = postgres.active()
    if generation.corpus != snapshot.id:
        raise DataError("retrieval_active_corpus_mismatch")
    vector = None
    if args.mode != "lexical":
        encoder = BgeEncoder(backend=args.backend, threads=args.threads)
        if encoder.profile != generation.profile:
            raise DataError("retrieval_embedding_profile_mismatch")
        vector = encoder.encode([text], is_query=True)[0]
    lanes = postgres.search_lanes(
        generation,
        filters,
        text=lexical_query(text, args.lexical_query) if args.mode != "dense" else None,
        vector=vector,
        top=args.top if args.mode in ("dense", "lexical") else LANE_DEPTH,
        approximate=args.hnsw,
    )
    hits = rank(lanes, args.mode)
    if args.mode == "rerank" and hits:
        hits = rerank(text, hits, MiniLM(threads=args.threads))
    hits = hits[: args.top]
    resolved = {}
    if args.evidence:
        filings = {ref.accession: ref for ref in snapshot.documents}
        by_accession: dict[str, list[Chunk]] = defaultdict(list)
        for row in hits:
            by_accession[row.hit.chunk.accession].append(row.hit.chunk)
        for accession, evidence_chunks in by_accession.items():
            if (filing := filings.get(accession)) is None:
                raise DataError("retrieval_evidence_outside_snapshot")
            resolved.update(evidence_batch(sec, snapshot, filing, evidence_chunks))
    results = []
    for result in hits:
        data = result.hit.model_dump(mode="json")
        if args.evidence:
            data["evidence"] = resolved[result.hit.chunk.id]
        for field in fields(result):
            if field.name != "hit" and (value := getattr(result, field.name)) is not None:
                data[field.name] = value
        results.append(data)
    return {
        "generation": generation.model_dump(mode="json"),
        "mode": args.mode,
        "search": ("hnsw" if args.hnsw else "exact") if vector is not None else "fts",
        "status": "ok" if results else "empty",
        "index_search_ms": {"dense": lanes.dense_ms, "lexical": lanes.lexical_ms},
        "hits": results,
    }


def execute(args: argparse.Namespace) -> int:
    action = args.retrieval_action
    chunks = ChunkStore()
    try:
        result: dict[str, object]
        if (
            action in ("stage", "embed")
            and args.limit_documents is not None
            and args.limit_documents < 1
        ):
            raise DataError("retrieval_invalid_document_limit")
        if action == "embed":
            result = _embed(args, chunks)
        elif action == "stage":
            manifest = chunks.manifest(args.manifest)
            generation, count = postgres.stage(
                manifest,
                args.profile,
                chunks,
                Vectors(),
                limit_documents=args.limit_documents,
            )
            result = {
                "generation": generation,
                "staged_documents": count,
                "remaining_documents": len(postgres.pending(generation)),
            }
        elif action == "activate":
            postgres.activate(args.generation)
            result = {"generation": args.generation, "activated": True}
        else:
            sec = SecStore(Cache())
            result = (
                _chunk(args, chunks, sec, sec.active()) if action == "chunk" else _search(args, sec)
            )
    except (DataError, ValidationError, OSError) as exc:
        reason = str(exc) if type(exc) is DataError else "retrieval_unavailable"
        if isinstance(exc, ValidationError):
            reason = "retrieval_invalid_request"
        status = (
            "unsupported"
            if reason
            in (
                "retrieval_unsupported_query",
                "retrieval_embedding_token_limit",
                "retrieval_reranker_query_token_limit",
            )
            else "error"
        )
        print(json.dumps({"error": reason, "status": status}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0
