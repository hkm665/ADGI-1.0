#!/usr/bin/env python3
"""Watch training checkpoints and append fixed-prompt generation probes.

The running trainer does not need to be restarted.  Whenever m.pt is stable for
a short period (meaning torch.save has finished), this script invokes
eval_checkpoint.py and appends:

  - probes/probe-step-<step>-<mtime>.json  (machine-readable)
  - probes/probe-history.jsonl             (one summary per evaluated checkpoint)
  - probes/训练回答记录.md                  (human-readable timeline)
  - probe-watch.log                        (watcher diagnostics)

The watcher is deliberately conservative: it evaluates one checkpoint at a
time, records failures, and waits for the next checkpoint instead of crashing.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def compact(text: str) -> str:
    return " ".join(str(text or "").split())


class ProbeWatcher:
    def __init__(self, args: argparse.Namespace):
        self.ckpt = Path(args.checkpoint).resolve()
        self.eval_script = Path(args.eval_script).resolve()
        self.out_dir = Path(args.out_dir).resolve()
        self.log_path = Path(args.log_file).resolve()
        self.max_new_tokens = args.max_new_tokens
        self.timeout = args.timeout
        self.stable_seconds = args.stable_seconds
        self.poll_seconds = args.poll_seconds
        self.once = args.once

        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.out_dir / "probe-history.jsonl"
        self.markdown_path = self.out_dir / "训练回答记录.md"
        self.state_path = self.out_dir / "watcher-state.json"

        self.state = self._load_state()

    def log(self, message: str) -> None:
        line = f"[{timestamp()}] {message}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _load_state(self) -> dict:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"last_success_sig": None, "last_attempt_sig": None, "last_attempt_at": 0.0}

    def _save_state(self) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def signature(self) -> tuple[int, int] | None:
        if not self.ckpt.exists():
            return None
        st = self.ckpt.stat()
        return st.st_mtime_ns, st.st_size

    def wait_for_stable(self) -> tuple[int, int]:
        """Return only after mtime/size are unchanged for stable_seconds."""
        candidate = None
        stable_since = 0.0
        while True:
            sig = self.signature()
            now = time.time()
            if sig is None:
                candidate = None
                stable_since = 0.0
                self.log(f"等待 checkpoint 出现：{self.ckpt}")
                time.sleep(self.poll_seconds)
                continue
            if sig != candidate:
                candidate = sig
                stable_since = now
                self.log(f"发现 checkpoint 写入/更新：mtime_ns={sig[0]} size={sig[1]}，等待写入稳定")
            elif now - stable_since >= self.stable_seconds:
                return sig
            time.sleep(self.poll_seconds)

    def evaluate(self, sig: tuple[int, int]) -> bool:
        mtime_ns, size = sig
        mtime_sec = mtime_ns / 1_000_000_000
        stamp = datetime.fromtimestamp(mtime_sec).strftime("%Y%m%d-%H%M%S")
        output_json = self.out_dir / f"probe-{stamp}-{mtime_ns}.json"

        # Avoid duplicate work after a successful evaluation.
        if output_json.exists():
            try:
                summary = json.loads(output_json.read_text(encoding="utf-8"))
                self.append_records(summary, sig, output_json)
                self.state["last_success_sig"] = f"{mtime_ns}:{size}"
                self._save_state()
                return True
            except Exception:
                output_json.unlink(missing_ok=True)

        cmd = [
            sys.executable,
            str(self.eval_script),
            "--checkpoint", str(self.ckpt),
            "--output", str(output_json),
            "--max-new-tokens", str(self.max_new_tokens),
        ]
        self.log(f"开始生成探针：{self.ckpt.name} size={size} max_new_tokens={self.max_new_tokens}")
        started = time.time()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            self.log(f"探针超时（>{self.timeout}s），跳过本存档，等待下一次。")
            return False
        except Exception as exc:
            self.log(f"探针启动失败：{type(exc).__name__}: {exc}")
            return False

        elapsed = time.time() - started
        if proc.returncode != 0 or not output_json.exists():
            tail_out = compact(proc.stdout)[-1200:]
            tail_err = compact(proc.stderr)[-2000:]
            self.log(
                f"探针失败 returncode={proc.returncode} elapsed={elapsed:.1f}s\n"
                f"STDOUT: {tail_out}\nSTDERR: {tail_err}"
            )
            return False

        try:
            summary = json.loads(output_json.read_text(encoding="utf-8"))
        except Exception as exc:
            self.log(f"探针结果 JSON 无法读取：{exc}; file={output_json}")
            return False

        self.append_records(summary, sig, output_json)
        self.state["last_success_sig"] = f"{mtime_ns}:{size}"
        self._save_state()
        self.log(
            f"探针完成 elapsed={elapsed:.1f}s step={summary.get('step')} "
            f"distinct3={summary.get('distinct3_ratio')} "
            f"最高频占比={summary.get('most_common_output_share')}"
        )
        return True

    def append_records(self, summary: dict, sig: tuple[int, int], output_json: Path) -> None:
        mtime_ns, size = sig
        record = {
            "evaluated_at": timestamp(),
            "checkpoint_mtime_ns": mtime_ns,
            "checkpoint_size": size,
            "result_file": str(output_json),
            **summary,
        }
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        step = summary.get("step", "?")
        tokens = summary.get("tokens", "?")
        if isinstance(tokens, int):
            tokens_text = f"{tokens:,}"
        else:
            tokens_text = str(tokens)

        lines = [
            "",
            f"## {timestamp()} · step {step} · {tokens_text} tokens",
            "",
            f"- distinct3：`{summary.get('distinct3_ratio')}`",
            f"- 最高频输出占比：`{summary.get('most_common_output_share')}`",
            f"- 原始结果：`{output_json.name}`",
            "",
        ]
        for row in summary.get("samples", []):
            lang = row.get("lang", "?")
            prompt = compact(row.get("prompt", ""))
            generated = compact(row.get("generated", "")) or "（空输出）"
            lines.append(f"- **[{lang}] {prompt}** → {generated}")
        lines.append("")

        with self.markdown_path.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def run(self) -> None:
        self.log(
            f"探针守护启动：checkpoint={self.ckpt} out={self.out_dir} "
            f"stable={self.stable_seconds}s poll={self.poll_seconds}s once={self.once}"
        )
        while True:
            sig = self.wait_for_stable()
            sig_key = f"{sig[0]}:{sig[1]}"
            now = time.time()

            if sig_key == self.state.get("last_success_sig"):
                if self.once:
                    self.log("当前 checkpoint 已评估过，--once 退出。")
                    return
                time.sleep(self.poll_seconds)
                continue

            # Avoid retrying a persistently broken checkpoint every poll cycle.
            if (
                sig_key == self.state.get("last_attempt_sig")
                and now - float(self.state.get("last_attempt_at", 0)) < 300
            ):
                if self.once:
                    self.log("当前 checkpoint 近期尝试失败，--once 退出；5 分钟后或新存档再试。")
                    return
                time.sleep(self.poll_seconds)
                continue

            self.state["last_attempt_sig"] = sig_key
            self.state["last_attempt_at"] = now
            self._save_state()

            ok = self.evaluate(sig)
            if not ok:
                self.log("本次探针未成功；等待 5 分钟重试，或等待下一个 checkpoint。")

            if self.once:
                return

            # Move away from the just-evaluated mtime before polling again.
            time.sleep(max(self.poll_seconds, 5))


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(root / "build" / "scratch-25m" / "m.pt"))
    p.add_argument("--eval-script", default=str(root / "build" / "eval_checkpoint.py"))
    p.add_argument("--out-dir", default=str(root / "build" / "probes"))
    p.add_argument("--log-file", default=str(root / "build" / "probe-watch.log"))
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--stable-seconds", type=int, default=30)
    p.add_argument("--poll-seconds", type=int, default=10)
    p.add_argument("--once", action="store_true", help="wait for a stable checkpoint, evaluate once, exit")
    a = p.parse_args()
    ProbeWatcher(a).run()


if __name__ == "__main__":
    main()
