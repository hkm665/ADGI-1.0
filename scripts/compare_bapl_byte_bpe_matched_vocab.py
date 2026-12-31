#!/usr/bin/env python3
"""Matched-vocabulary BAPL vs byte-BPE synthetic held-out cost comparison."""
from __future__ import annotations
import argparse, json, random, sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.open_growth_tokenizer import BoundaryAwarePhraseTokenizer, _fixed_width_token_id_stream_size, _lexical_spans

def _values(scenario: str, size: int, heldout: bool, seed: int) -> list[str]:
    if scenario == "repetitive":
        alphabet = [f"repeat{index}" for index in range(8)]
        offset = (seed * 5 + (3 if heldout else 0)) % len(alphabet)
        return [alphabet[(index * 5 + index // 11 + offset) % len(alphabet)] for index in range(size)]
    if scenario == "periodic":
        pattern = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
        offset = (seed * 2 + (2 if heldout else 0)) % len(pattern)
        return [pattern[(index + offset) % len(pattern)] for index in range(size)]
    if scenario == "high-cardinality":
        prefix = f"heldout{seed}" if heldout else f"train{seed}"
        return [f"{prefix}unique{index:08d}" for index in range(size)]
    if scenario == "mixed-multilingual":
        pattern = ["自然语言", "因果推理", "模型学习", "Transformer", "上下文", "representation", "可扩展", "验证"]
        offset = (seed * 3 + (3 if heldout else 0)) % len(pattern)
        return [pattern[(index * 3 + offset) % len(pattern)] for index in range(size)]
    if scenario == "independent-mixed":
        # Train and held-out samples are independently drawn from the same
        # motif/noise distribution. This tests transfer beyond rotated copies
        # of one deterministic sequence; it remains synthetic, not natural data.
        motifs = (
            ("视觉", "初始", "条件"),
            ("因果", "关系", "预测"),
            ("model", "learns", "context"),
            ("dynamic", "capacity", "growth"),
            ("token", "stream", "cost"),
            ("缺失", "证据", "不确定"),
            ("language", "structure", "generalization"),
            ("memory", "retrieval", "relevance"),
        )
        noise = (
            "观察", "结果", "变量", "机制", "变化", "学习", "模型", "输入",
            "output", "reasoning", "signal", "state", "update", "能力",
            "扩展", "验证", "数据", "样本", "训练", "测试", "contextual",
            "causal", "representation", "sequence",
        )
        rng = random.Random(seed * 1009 + (7919 if heldout else 0))
        values = []
        while len(values) < size:
            if rng.random() < 0.72:
                values.extend(motifs[rng.randrange(len(motifs))])
            else:
                values.append(noise[rng.randrange(len(noise))])
        return values[:size]
    raise ValueError(f"unknown scenario: {scenario}")

def _documents(scenario: str, size: int, heldout: bool, seed: int) -> list[str]:
    values = _values(scenario, size, heldout, seed)
    chunk = max(1, size // 4)
    return [" ".join(values[start:start + chunk]) for start in range(0, size, chunk)]

def _metadata_bytes(tokenizer) -> int:
    return len(json.dumps(tokenizer.to_metadata(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))

def _measure(tokenizer, documents: list[str]) -> dict:
    encoded = [tokenizer.encode(document, add_bos=False) for document in documents]
    token_count = sum(map(len, encoded))
    stream_bytes = sum(_fixed_width_token_id_stream_size(ids) for ids in encoded)
    raw_bytes = sum(len(document.encode("utf-8")) for document in documents)
    assert all(tokenizer.decode(ids, errors="strict") == document for ids, document in zip(encoded, documents))
    metadata_bytes = _metadata_bytes(tokenizer)
    return {"documents":len(documents),"raw_utf8_bytes":raw_bytes,"token_count":token_count,
            "token_stream_uint64_bytes":stream_bytes,"metadata_bytes":metadata_bytes,
            "total_serialized_bytes":stream_bytes+metadata_bytes}

def _train_bapl(documents, max_new_tokens, work_budget, max_phrase_units=None):
    tracemalloc.start(); started=time.perf_counter()
    tokenizer=BoundaryAwarePhraseTokenizer.train(documents,max_new_tokens=max_new_tokens,max_mining_work=work_budget,max_phrase_units=max_phrase_units)
    elapsed=time.perf_counter()-started; _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
    return tokenizer,elapsed,peak

def _train_bpe(documents,vocab_size):
    tracemalloc.start(); started=time.perf_counter()
    tokenizer=ByteBPETokenizer.train(documents,vocab_size=vocab_size,min_frequency=2)
    elapsed=time.perf_counter()-started; _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
    return tokenizer,elapsed,peak

def run_case(scenario,size,max_new_tokens,work_budget,seed,max_phrase_units=None):
    training=_documents(scenario,size,False,seed); heldout=_documents(scenario,size,True,seed)
    bapl,bapl_seconds,bapl_peak=_train_bapl(training,max_new_tokens,work_budget,max_phrase_units)
    bpe,bpe_seconds,bpe_peak=_train_bpe(training,bapl.vocab_size)
    byte_fallback,fallback_seconds,fallback_peak=_train_bpe(training,ByteBPETokenizer.BASE_VOCAB_SIZE)
    bapl_train,bpe_train=_measure(bapl,training),_measure(bpe,training)
    bapl_holdout,bpe_holdout=_measure(bapl,heldout),_measure(bpe,heldout)
    fallback_train,fallback_holdout=_measure(byte_fallback,training),_measure(byte_fallback,heldout)
    matched=bapl.vocab_size==bpe.vocab_size
    return {"schema":"adgi-bapl-byte-bpe-matched-vocab-v1","scenario":scenario,"seed":seed,
      "training_lexical_items":size,"heldout_lexical_items":size,"requested_bapl_new_phrases":max_new_tokens,
      "requested_bapl_max_phrase_units":max_phrase_units,
      "bapl_vocab_size":bapl.vocab_size,"byte_bpe_vocab_size":bpe.vocab_size,"matched_vocabulary":matched,
      "bapl_phrase_count":len(bapl.phrases),"byte_bpe_merge_count":len(bpe.merges),
      "bapl_phrases":[{"text":phrase.decode("utf-8"),"utf8_bytes":len(phrase),"lexical_units":len(_lexical_spans(phrase.decode("utf-8")))} for phrase in bapl.phrases],
      "byte_fallback_vocab_size":byte_fallback.vocab_size,"byte_fallback_merge_count":len(byte_fallback.merges),
      "bapl_training_seconds":round(bapl_seconds,6),"byte_bpe_training_seconds":round(bpe_seconds,6),"byte_fallback_training_seconds":round(fallback_seconds,6),
      "bapl_tracemalloc_peak_bytes":bapl_peak,"byte_bpe_tracemalloc_peak_bytes":bpe_peak,"byte_fallback_tracemalloc_peak_bytes":fallback_peak,
      "bapl_training":bapl_train,"byte_bpe_training":bpe_train,"bapl_heldout":bapl_holdout,"byte_bpe_heldout":bpe_holdout,
      "byte_fallback_training":fallback_train,"byte_fallback_heldout":fallback_holdout,
      "heldout_total_cost_delta_bytes_bapl_minus_bpe":bapl_holdout["total_serialized_bytes"]-bpe_holdout["total_serialized_bytes"] if matched else None,
      "heldout_total_cost_delta_bytes_bapl_minus_byte_fallback":bapl_holdout["total_serialized_bytes"]-fallback_holdout["total_serialized_bytes"],
      "scope":"deterministic synthetic tokenizer-only comparison; no OASST1, no model training, no optimizer, no weight updates"}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--scenario",choices=("repetitive","periodic","high-cardinality","mixed-multilingual","independent-mixed"),required=True)
    parser.add_argument("--tokens",type=int,default=256); parser.add_argument("--max-new-tokens",type=int,default=4)
    parser.add_argument("--max-mining-work",type=int,default=100_000_000); parser.add_argument("--max-phrase-units",type=int); parser.add_argument("--seed",type=int,default=0); args=parser.parse_args()
    if args.tokens<8 or args.max_new_tokens<0 or args.max_mining_work<1 or args.seed<0 or (args.max_phrase_units is not None and args.max_phrase_units<1): parser.error("tokens must be >= 8, work positive, and phrase limits positive")
    print(json.dumps(run_case(args.scenario,args.tokens,args.max_new_tokens,args.max_mining_work,args.seed,args.max_phrase_units),sort_keys=True)); return 0
if __name__=="__main__": raise SystemExit(main())
