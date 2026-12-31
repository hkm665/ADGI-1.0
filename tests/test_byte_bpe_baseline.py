import json
import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from scripts.run_byte_bpe_baseline import (
    content_bytes_in_block,
    target_content_bytes,
    evaluate_bits_per_byte,
)


class ByteBPEBaselineTests(unittest.TestCase):
    def test_byte_and_bpe_account_for_identical_utf8_content_bytes(self):
        text = "中文 English 😀"
        byte = ByteTokenizer()
        bpe = ByteBPETokenizer.train([text, "another training sample"], vocab_size=280)
        byte_ids = byte.encode(text, add_bos=True, add_eos=True)
        bpe_ids = bpe.encode(text, add_bos=True, add_eos=True)
        self.assertEqual(
            content_bytes_in_block(byte, byte_ids),
            len(text.encode("utf-8")),
        )
        self.assertEqual(
            content_bytes_in_block(bpe, bpe_ids),
            len(text.encode("utf-8")),
        )
        self.assertEqual(
            content_bytes_in_block(byte, byte_ids),
            content_bytes_in_block(bpe, bpe_ids),
        )
        # The first token is context, while EOS is a control target.
        self.assertEqual(target_content_bytes(byte, byte_ids), len(text.encode("utf-8")))
        self.assertEqual(target_content_bytes(bpe, bpe_ids), len(text.encode("utf-8")))
        # Next-token loss starts at position 1; BOS is context, not a target.
        self.assertEqual(content_bytes_in_block(byte, byte_ids[1:]), len(text.encode("utf-8")))
        self.assertEqual(content_bytes_in_block(bpe, bpe_ids[1:]), len(text.encode("utf-8")))

    def test_bpb_evaluator_runs_for_byte_and_bpe_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "corpus.jsonl"
            rows = []
            for index in range(12):
                text = (
                    f"中文对话验证样本 {index}，天气与出行问题。"
                    if index % 2 == 0
                    else f"English validation dialogue {index}, about weather and travel."
                )
                rows.append({"id": f"doc-{index}", "text": text})
            data.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )

            for name, tokenizer in (
                ("byte", ByteTokenizer()),
                ("bpe", ByteBPETokenizer.train(
                    [row["text"] for row in rows[:8]], vocab_size=280
                )),
            ):
                config = NativeTransformerConfig(
                    vocab_size=tokenizer.vocab_size,
                    d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
                    d_ff=64, max_seq_len=32,
                )
                model = build_model(config)
                checkpoint = root / f"{name}.pt"
                torch.save({
                    "tokenizer_metadata": tokenizer.to_metadata(),
                    "model_config": config.to_dict(),
                    "model_state": model.state_dict(),
                }, checkpoint)
                metrics = evaluate_bits_per_byte(
                    checkpoint, str(data), seed=17,
                    validation_fraction=0.25, max_seq_len=32, batch_size=2,
                )
                self.assertGreater(metrics["all"]["utf8_bytes"], 0)
                self.assertGreater(metrics["all"]["target_tokens"], 0)
                self.assertGreater(metrics["all"]["bits_per_byte"], 0)
                self.assertGreater(metrics["context_coverage"]["block_count"], 0)


if __name__ == "__main__":
    unittest.main()
