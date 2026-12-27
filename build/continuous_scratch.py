#!/usr/bin/env python3
"""Continuous from-scratch dialogue training with visible progress and resumable checkpoints.

The stock trainer only flushes stdout at the end, so a multi-day run is a black box.
This keeps one line per 20 steps and a checkpoint every 500 steps, and stops at a
token budget rather than at an epoch count: 20 tokens/parameter is the target.
"""
import argparse, hashlib, json, math, os, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

class StatefulRandomSampler(torch.utils.data.Sampler):
    """Random sampler whose permutation and cursor survive checkpoints.

    This sampler is intended for DataLoader(num_workers=0): after each batch is
    consumed, its cursor identifies the next not-yet-trained sample exactly.
    """

    def __init__(self, data_source, seed: int = 17):
        self.data_source = data_source
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)
        self.epoch = 0
        self.permutation = torch.randperm(len(data_source), generator=self.generator).tolist()
        self.cursor = 0

    def __iter__(self):
        if self.cursor >= len(self.permutation):
            self.epoch += 1
            self.permutation = torch.randperm(
                len(self.data_source), generator=self.generator
            ).tolist()
            self.cursor = 0
        while self.cursor < len(self.permutation):
            index = self.permutation[self.cursor]
            self.cursor += 1
            yield index

    def __len__(self):
        return len(self.data_source)

    def state_dict(self):
        return {
            "version": 1,
            "dataset_length": len(self.data_source),
            "epoch": self.epoch,
            "permutation": list(self.permutation),
            "cursor": self.cursor,
            "generator_state": self.generator.get_state(),
        }

    def load_state_dict(self, state):
        if not isinstance(state, dict) or state.get("version") != 1:
            raise ValueError("unsupported sampler checkpoint state")
        if state.get("dataset_length") != len(self.data_source):
            raise ValueError("sampler checkpoint dataset length mismatch")
        permutation = state.get("permutation")
        if (
            not isinstance(permutation, list)
            or len(permutation) != len(self.data_source)
            or any(
                isinstance(index, bool) or not isinstance(index, int)
                for index in permutation
            )
            or sorted(permutation) != list(range(len(self.data_source)))
        ):
            raise ValueError("sampler checkpoint permutation is invalid")
        cursor = state.get("cursor")
        epoch = state.get("epoch")
        if isinstance(cursor, bool) or not isinstance(cursor, int) or not 0 <= cursor <= len(permutation):
            raise ValueError("sampler checkpoint cursor is invalid")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("sampler checkpoint epoch is invalid")
        generator_state = state.get("generator_state")
        if not isinstance(generator_state, torch.Tensor):
            raise ValueError("sampler checkpoint generator state is invalid")
        # Checkpoints are loaded with map_location=device, so force RNG state
        # back to CPU before passing it to the CPU sampler generator.
        generator_state = generator_state.detach().cpu()
        # Validate generator state before mutating the sampler fields.
        probe = torch.Generator()
        probe.set_state(generator_state)
        self.permutation = list(permutation)
        self.cursor = cursor
        self.epoch = epoch
        self.generator.set_state(generator_state)



from adgi.native_dialogue_sft_data import DialogueSFTDataset, collate_dialogue_sft, load_dialogue_jsonl
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import NativeTransformerConfig, build_model
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_rng_state():
    """Capture process RNG streams needed for reproducible checkpoint resume."""
    return {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state):
    """Restore RNG streams after model/optimizer/sampler restoration."""
    if not isinstance(state, dict):
        raise ValueError("checkpoint RNG state must be a mapping")
    required = {"python", "torch_cpu", "torch_cuda"}
    if not required.issubset(state):
        raise ValueError("checkpoint RNG state is incomplete")
    cpu_state = state["torch_cpu"]
    if not isinstance(cpu_state, torch.Tensor):
        raise ValueError("checkpoint CPU RNG state is invalid")
    cuda_states = state["torch_cuda"]
    if not isinstance(cuda_states, list):
        raise ValueError("checkpoint CUDA RNG states are invalid")
    # map_location may move RNG byte tensors; generators require CPU state tensors.
    random.setstate(state["python"])
    torch.set_rng_state(cpu_state.detach().cpu())
    if cuda_states and torch.cuda.is_available():
        if len(cuda_states) != torch.cuda.device_count():
            raise ValueError("checkpoint CUDA RNG device count mismatch")
        torch.cuda.set_rng_state_all([item.detach().cpu() for item in cuda_states])


def save_checkpoint_atomic(payload, checkpoint_path: Path) -> None:
    """Write a complete checkpoint before replacing the last known-good file."""
    temporary_path = checkpoint_path.with_name(
        f".{checkpoint_path.name}.{os.getpid()}.tmp"
    )
    try:
        torch.save(payload, temporary_path)
        with temporary_path.open("rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary_path, checkpoint_path)
        # Persist the directory entry update as well as the checkpoint bytes.
        directory_fd = os.open(str(checkpoint_path.parent), os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()



def select_tokenizer_examples(examples, limit: int):
    """Choose a deterministic, language-stratified sample spread across the corpus.

    The dialogue JSONL preserves source-tree order. Taking examples[:limit] can
    overrepresent whichever languages happen to occur first, so allocate the
    tokenizer budget proportionally by language and sample evenly within each
    language bucket. Training examples themselves are not resampled or reweighted.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("tokenizer_examples must be a positive integer")
    if limit >= len(examples):
        return list(examples)

    buckets = {}
    for index, example in enumerate(examples):
        language = getattr(example, "language", None)
        if not isinstance(language, str) or not language:
            raise ValueError("every tokenizer example must have a language")
        buckets.setdefault(language, []).append(index)

    total = len(examples)
    exact = {language: limit * len(indices) / total
             for language, indices in buckets.items()}
    quotas = {language: int(math.floor(value))
              for language, value in exact.items()}
    remaining = limit - sum(quotas.values())
    order = sorted(
        buckets,
        key=lambda language: (-(exact[language] - quotas[language]), language),
    )
    for language in order[:remaining]:
        quotas[language] += 1

    selected = set()
    for language, indices in buckets.items():
        quota = quotas[language]
        if quota == 0:
            continue
        # Midpoint sampling covers the complete source-ordered language bucket.
        for slot in range(quota):
            local_index = ((2 * slot + 1) * len(indices)) // (2 * quota)
            selected.add(indices[min(local_index, len(indices) - 1)])

    if len(selected) != limit:
        raise AssertionError(
            f"tokenizer sample size mismatch: expected {limit}, got {len(selected)}"
        )
    return [example for index, example in enumerate(examples) if index in selected]



def count_sft_batch_tokens(batch):
    """Return non-padding input tokens and assistant target tokens separately.

    Labels use -100 for context/prompt positions; count labels rather than input
    mask positions so SFT learning budgets measure tokens that contribute to loss.
    """
    input_tokens = int(batch["attention_mask"].sum().item())
    # Cross-entropy pairs logits[:, :-1] with labels[:, 1:]; label[0] is never scored.
    target_tokens = int(batch["labels"][:, 1:].ne(-100).sum().item())
    return input_tokens, target_tokens


def cap_sft_batch_targets(batch, max_target_tokens: int) -> int:
    """Mask excess scored labels so a final batch cannot overshoot the token budget."""
    if isinstance(max_target_tokens, bool) or not isinstance(max_target_tokens, int) or max_target_tokens < 0:
        raise ValueError("max_target_tokens must be a non-negative integer")
    scored = batch["labels"][:, 1:].ne(-100).nonzero(as_tuple=False)
    if scored.shape[0] > max_target_tokens:
        excess = scored[max_target_tokens:]
        batch["labels"][excess[:, 0], excess[:, 1] + 1] = -100
    return count_sft_batch_tokens(batch)[1]


def has_sft_targets(batch) -> bool:
    """Whether a batch contains at least one token actually scored by causal SFT loss."""
    return count_sft_batch_tokens(batch)[1] > 0


def grad_scaler_skipped_step(previous_scale: float, current_scale: float) -> bool:
    """GradScaler lowers its scale when it skips an optimizer update for overflow."""
    return current_scale < previous_scale


def validate_training_dataset(dataset_length: int, supervised_target_tokens: int, *, token_budget: int, warmup_steps: int, batch_size: int) -> None:
    """Reject configurations that cannot make forward progress before training starts."""
    values = {
        "dataset_length": dataset_length,
        "supervised_target_tokens": supervised_target_tokens,
        "token_budget": token_budget,
        "warmup_steps": warmup_steps,
        "batch_size": batch_size,
    }
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
    if dataset_length <= 0:
        raise ValueError("training dataset is empty; refusing to enter a no-progress loop")
    if supervised_target_tokens <= 0:
        raise ValueError("training dataset contains no scored assistant targets")
    if token_budget <= 0:
        raise ValueError("token_budget must be positive")
    if warmup_steps <= 0:
        raise ValueError("warmup_steps must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")


def select_training_examples(all_examples, max_examples: int, *, seed: int = 17):
    """Select a deterministic random subset across the entire source, not its prefix."""
    if isinstance(max_examples, bool) or not isinstance(max_examples, int) or max_examples < 0:
        raise ValueError("max_examples must be a non-negative integer")
    examples = list(all_examples)
    if not max_examples or max_examples >= len(examples):
        return examples
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    selected_indices = sorted(random.Random(seed).sample(range(len(examples)), max_examples))
    return [examples[index] for index in selected_indices]


def load_or_train_tokenizer(
    examples,
    tokenizer_path: Path,
    *,
    training_data_sha256: str,
    max_examples: int,
    tokenizer_examples: int,
    vocab_size: int,
    selection_seed: int = 17,
):
    """Load only a tokenizer proven to match this exact corpus/configuration."""
    contract = {
        "contract_version": 2,
        "training_data_sha256": training_data_sha256,
        "max_examples": max_examples,
        "tokenizer_examples": tokenizer_examples,
        "vocab_size": vocab_size,
        "sample_strategy": "language-proportional-midpoint-v1",
        "training_example_selection": "deterministic-global-random-v2",
        "selection_seed": selection_seed,
    }
    if tokenizer_path.exists():
        metadata = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        if metadata.get("_adgi_training_contract") != contract:
            raise RuntimeError(
                "existing tokenizer training contract mismatch; use a fresh output "
                "directory or remove tokenizer.json to rebuild it"
            )
        return ByteBPETokenizer.from_metadata(metadata)

    selected = select_tokenizer_examples(examples, tokenizer_examples)
    tokenizer = ByteBPETokenizer.train(
        [text for example in selected for _role, text in example.turns],
        vocab_size=vocab_size,
    )
    metadata = tokenizer.to_metadata()
    metadata["_adgi_training_contract"] = contract
    tokenizer_path.write_text(
        json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
    )
    return tokenizer

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--kv-heads", type=int, default=4)
    p.add_argument("--ffn-dim", type=int, default=1408)
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--token-budget", type=int, default=514_000_000)
    p.add_argument("--max-examples", type=int, default=8000)
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--tokenizer-examples", type=int, default=800)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--amp", default="auto", choices=("auto","bf16","fp16","none"))
    p.add_argument("--device", default="auto", choices=("auto","cpu","cuda"))
    p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()

    # Seed all process RNG streams before tokenizer/model construction.
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

    if a.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = a.device
    if device == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 2))
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    training_data_sha256 = sha256_file(Path(a.train_jsonl))
    dataset_contract = {
        "max_examples": a.max_examples,
        "example_selection_strategy": "deterministic-global-random-v2",
        "example_selection_seed": a.seed,
        "max_seq_len": a.max_seq_len,
        "batch_size": a.batch_size,
        "seed": a.seed,
        "tokenizer_examples": a.tokenizer_examples,
        "vocab_size": a.vocab_size,
    }
    all_examples = load_dialogue_jsonl(a.train_jsonl)
    examples = select_training_examples(all_examples, a.max_examples, seed=a.seed)
    tok_path = out / "tokenizer.json"
    tok = load_or_train_tokenizer(
        examples,
        tok_path,
        training_data_sha256=training_data_sha256,
        max_examples=a.max_examples,
        tokenizer_examples=a.tokenizer_examples,
        vocab_size=a.vocab_size,
        selection_seed=a.seed,
    )
    ds = DialogueSFTDataset(examples, tokenizer=tok, max_seq_len=a.max_seq_len)
    validate_training_dataset(
        len(ds),
        int(ds.supervised_target_token_count),
        token_budget=a.token_budget,
        warmup_steps=a.warmup_steps,
        batch_size=a.batch_size,
    )
    sampler = StatefulRandomSampler(ds, seed=a.seed)
    # Exact cursor restoration depends on no worker-side batch prefetch.
    dl = DataLoader(
        ds, batch_size=a.batch_size, sampler=sampler, shuffle=False,
        collate_fn=collate_dialogue_sft, num_workers=0,
    )
    cfg = NativeTransformerConfig(vocab_size=tok.vocab_size, d_model=a.d_model, n_layers=a.layers,
                                  n_heads=a.heads, n_kv_heads=a.kv_heads, d_ff=a.ffn_dim,
                                  max_seq_len=a.max_seq_len, context_types=6)
    model = build_model(cfg).to(device)
    n_params = sum(x.numel() for x in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    model.train()
    amp_dtype = None
    if a.amp == "bf16" or (a.amp == "auto" and device == "cpu"):
        amp_dtype = torch.bfloat16
    elif a.amp == "fp16" or (a.amp == "auto" and device == "cuda"):
        amp_dtype = torch.float16
    use_amp = amp_dtype is not None
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device == "cuda" and amp_dtype == torch.float16)
    )
    precision_contract = {
        "device_type": device,
        "amp_dtype": str(amp_dtype),
        "scaler_enabled": scaler.is_enabled(),
    }
    optimization_contract = {
        "lr": a.lr,
        "warmup_steps": a.warmup_steps,
        "token_budget": a.token_budget,
    }
    # `tokens` is now successful assistant-target tokens only (accounting v2).
    step, tokens, best = 0, 0, float("inf")
    input_tokens = skipped_input_tokens = skipped_target_tokens = skipped_batches = 0
    consecutive_skips = 0
    ckpt = out / "m.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        # Validate data/model contracts before mutating model or optimizer state.
        if (
            "training_data_sha256" in state
            and state["training_data_sha256"] != training_data_sha256
        ):
            raise RuntimeError("checkpoint training data fingerprint mismatch")
        if "dataset_contract" in state and state["dataset_contract"] != dataset_contract:
            raise RuntimeError("checkpoint dialogue dataset contract mismatch")
        if "model_config" in state and state["model_config"] != cfg.to_dict():
            raise RuntimeError("checkpoint model configuration mismatch")
        if (
            "optimization_contract" in state
            and state["optimization_contract"] != optimization_contract
        ):
            raise RuntimeError("checkpoint optimization contract mismatch")
        if (
            "precision_contract" in state
            and state["precision_contract"] != precision_contract
        ):
            raise RuntimeError("checkpoint precision contract mismatch")
        if (
            "tokenizer_metadata" in state
            and state["tokenizer_metadata"] != tok.to_metadata()
        ):
            raise RuntimeError("checkpoint tokenizer metadata mismatch")
        if state.get("token_accounting_version", 1) != 2:
            raise RuntimeError(
                "checkpoint uses legacy input-token budgeting; start a fresh output "
                "directory because token-budget semantics changed to supervised targets"
            )
        if "sampler" in state:
            # Validate the saved permutation/cursor before loading any weights.
            sampler_probe = StatefulRandomSampler(ds, seed=a.seed)
            sampler_probe.load_state_dict(state["sampler"])
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"])
        step = state["step"]; tokens = state["tokens"]
        input_tokens = int(state.get("input_tokens", 0))
        skipped_input_tokens = int(state.get("skipped_input_tokens", 0))
        skipped_target_tokens = int(state.get("skipped_target_tokens", 0))
        skipped_batches = int(state.get("skipped_batches", 0))
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        elif scaler.is_enabled():
            print(
                "WARNING: legacy checkpoint has no GradScaler state; "
                "fp16 scale restarts from the default",
                flush=True,
            )
        if "sampler" in state:
            sampler.load_state_dict(state["sampler"])
            print(
                f"restored sampler epoch={sampler.epoch} "
                f"cursor={sampler.cursor}/{len(sampler)}",
                flush=True,
            )
        else:
            print(
                "WARNING: legacy checkpoint has no sampler state; "
                "model/optimizer resume is possible but data order restarts from seed",
                flush=True,
            )
        if "rng_state" in state:
            restore_rng_state(state["rng_state"])
        else:
            print(
                "WARNING: checkpoint has no process RNG state; resumed training is not exactly reproducible",
                flush=True,
            )
        del state
        import gc; gc.collect()
        print(f"resumed at step={step} tokens={tokens:,}", flush=True)
    (out / "config.json").write_text(json.dumps({"parameters": n_params, "rows": len(ds), "args": vars(a)}, indent=1))
    from collections import Counter
    source_language_counts = dict(sorted(Counter(ex.language for ex in all_examples).items()))
    selected_language_counts = dict(sorted(Counter(ex.language for ex in examples).items()))
    print(f"source_examples={len(all_examples)} source_languages={source_language_counts} "
          f"selected_examples={len(examples)} selected_languages={selected_language_counts} "
          f"selection=deterministic-global-random-v2 seed={a.seed}", flush=True)
    print(f"params={n_params:,} windows={len(ds)} steps/epoch={len(dl)} "
          f"assistant_target_token_budget={a.token_budget:,} "
          f"({a.token_budget/n_params:.1f} target tokens/param) "
          f"dataset_target_tokens={ds.supervised_target_token_count:,}", flush=True)

    print(f"device={device} amp={amp_dtype} batch={a.batch_size}", flush=True)
    t0 = time.time(); t_last = t0; tok_last = tokens  # after a resume, do not count old tokens as throughput
    while tokens < a.token_budget:
        data_iterator = iter(dl)
        while tokens < a.token_budget:
            try:
                batch = next(data_iterator)
            except StopIteration:
                break
            # Fixed width: variable batch widths make oneDNN cache kernels/workspaces
            # per shape and RSS grows until the 4 GB box OOM-kills the run. Windows are
            # already close to max_seq_len, so padding waste is small.
            width = batch["input_ids"].size(1)
            if width < a.max_seq_len:
                padn = a.max_seq_len - width
                batch["input_ids"] = torch.nn.functional.pad(batch["input_ids"], (0, padn), value=0)
                batch["labels"] = torch.nn.functional.pad(batch["labels"], (0, padn), value=-100)
                batch["attention_mask"] = torch.nn.functional.pad(batch["attention_mask"], (0, padn), value=0)
            batch_input_tokens, batch_target_tokens = count_sft_batch_tokens(batch)
            remaining_target_budget = a.token_budget - tokens
            if batch_target_tokens > remaining_target_budget:
                batch_target_tokens = cap_sft_batch_targets(batch, remaining_target_budget)
            if batch_target_tokens == 0:
                # Do not run an optimizer step for an all-masked batch: it would
                # advance the step counter without advancing the learning budget.
                skipped_input_tokens += batch_input_tokens
                skipped_batches += 1
                consecutive_skips += 1
                print(
                    f"step={step} batch has zero scored assistant targets; skipping",
                    flush=True,
                )
                if consecutive_skips >= max(100, len(dl) * 2):
                    raise RuntimeError(
                        "too many consecutive batches without scored assistant targets; "
                        "stopping without advancing target-token budget"
                    )
                continue
            batch = {k: v.to(device) for k, v in batch.items()}
            # The decay schedule follows successful supervised target tokens, not
            # context tokens or batches that were skipped without an optimizer update.
            lr = a.lr * min(1.0, (step + 1) / a.warmup_steps) * (0.1 + 0.9 * (1 - tokens / a.token_budget))
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                logits = model(batch["input_ids"], attention_mask=batch["attention_mask"])["logits"]
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.shape[-1]).float(), batch["labels"][:, 1:].reshape(-1),
                    ignore_index=-100)
            if not torch.isfinite(loss):
                print(
                    f"step={step} non-finite loss={loss.item()}; skipping batch",
                    flush=True,
                )
                opt.zero_grad(set_to_none=True)
                skipped_input_tokens += batch_input_tokens
                skipped_target_tokens += batch_target_tokens
                skipped_batches += 1
                consecutive_skips += 1
                if consecutive_skips >= max(100, len(dl) * 2):
                    raise RuntimeError("too many consecutive non-finite batches; stopping without advancing target-token budget")
                continue

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                print(
                    f"step={step} non-finite grad_norm={grad_norm.item()}; "
                    "skipping optimizer update",
                    flush=True,
                )
                opt.zero_grad(set_to_none=True)
                scaler.update()
                skipped_input_tokens += batch_input_tokens
                skipped_target_tokens += batch_target_tokens
                skipped_batches += 1
                consecutive_skips += 1
                if consecutive_skips >= max(100, len(dl) * 2):
                    raise RuntimeError("too many consecutive non-finite batches; stopping without advancing target-token budget")
                continue

            scale_before_step = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            scale_after_step = scaler.get_scale()
            if grad_scaler_skipped_step(scale_before_step, scale_after_step):
                # GradScaler can suppress optimizer.step() after detecting overflow.
                # Such a batch must not advance the successful-step/token budget.
                print(
                    f"step={step} GradScaler skipped optimizer update "
                    f"(scale {scale_before_step:g}->{scale_after_step:g}); skipping batch",
                    flush=True,
                )
                opt.zero_grad(set_to_none=True)
                skipped_input_tokens += batch_input_tokens
                skipped_target_tokens += batch_target_tokens
                skipped_batches += 1
                consecutive_skips += 1
                if consecutive_skips >= max(100, len(dl) * 2):
                    raise RuntimeError(
                        "too many GradScaler overflow skips; stopping without advancing target-token budget"
                    )
                continue
            step += 1
            tokens += batch_target_tokens
            input_tokens += batch_input_tokens
            consecutive_skips = 0
            if step % a.log_every == 0:
                now = time.time()
                tps = (tokens - tok_last) / max(now - t_last, 1e-6)
                eta = (a.token_budget - tokens) / max(tps, 1e-6) / 86400
                try:
                    rss_mb = int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0]) // 1024
                except Exception:
                    rss_mb = -1
                vram_mb = int(torch.cuda.max_memory_allocated() / 1e6) if device == "cuda" else -1
                print(f"step={step} target_tokens={tokens:,} ({tokens/n_params:.2f}/param) "
                      f"input_tokens={input_tokens:,} skipped_batches={skipped_batches} "
                      f"skipped_target_tokens={skipped_target_tokens:,} loss={loss.item():.4f} "
                      f"lr={lr:.2e} {tps:,.0f} tok/s ETA={eta:.1f}d ppl={math.exp(min(loss.item(),20)):.1f} "
                      f"rss={rss_mb}MB vram={vram_mb}MB", flush=True)
                t_last, tok_last = now, tokens
            if step % a.save_every == 0:
                save_checkpoint_atomic({
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "step": step,
                    "tokens": tokens,
                    "token_accounting_version": 2,
                    "input_tokens": input_tokens,
                    "skipped_input_tokens": skipped_input_tokens,
                    "skipped_target_tokens": skipped_target_tokens,
                    "skipped_batches": skipped_batches,
                    "model_config": cfg.to_dict(),
                    "tokenizer_metadata": tok.to_metadata(),
                    "sampler": sampler.state_dict(),
                    "training_data_sha256": training_data_sha256,
                    "dataset_contract": dataset_contract,
                    "optimization_contract": optimization_contract,
                    "precision_contract": precision_contract,
                    "scaler": scaler.state_dict(),
                    "rng_state": capture_rng_state(),
                }, ckpt)
    save_checkpoint_atomic({
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "step": step,
        "tokens": tokens,
        "token_accounting_version": 2,
        "input_tokens": input_tokens,
        "skipped_input_tokens": skipped_input_tokens,
        "skipped_target_tokens": skipped_target_tokens,
        "skipped_batches": skipped_batches,
        "model_config": cfg.to_dict(),
        "tokenizer_metadata": tok.to_metadata(),
        "sampler": sampler.state_dict(),
        "training_data_sha256": training_data_sha256,
        "dataset_contract": dataset_contract,
        "optimization_contract": optimization_contract,
        "precision_contract": precision_contract,
        "scaler": scaler.state_dict(),
        "rng_state": capture_rng_state(),
    }, ckpt)
    print(f"DONE steps={step} assistant_target_tokens={tokens:,} input_tokens={input_tokens:,} "
          f"skipped_batches={skipped_batches} skipped_target_tokens={skipped_target_tokens:,} "
          f"elapsed={(time.time()-t0)/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
