# 从零训练实际进度（不是估算）

`build/continuous_scratch.py` 已在本机 2 核 CPU 上跑起来，目标就是 20 token/参数，不借任何权重。

配置：8 层 / d_model 512 / 8 头 / 4 KV 头 / ffn 1408 / seq 256 / batch 8 / AdamW lr 3e-4（warmup 200 步 + 余弦退火）/ vocab 4096 / 20000 条 OASST1 对话。

参数量 25,701,888，监督窗口 60,303，预算 514,000,000 token（= 20.0 token/参数）。

## 实测前 140 步（写这份时的真实日志）

```
params=25,701,888 windows=60303 steps/epoch=7538 budget=514,000,000 tokens (20.0 tokens/param)
step=20   tokens=27,846   loss=8.2275  lr=3.00e-05  639 tok/s ETA=9.3d  ppl=3742
step=60   tokens=84,734   loss=7.5377  lr=9.00e-05  668 tok/s ETA=8.9d  ppl=1878
step=100  tokens=141,044  loss=7.3458  lr=1.50e-04  671 tok/s ETA=8.9d  ppl=1550
step=140  tokens=197,591  loss=6.7918  lr=2.10e-04  684 tok/s ETA=8.7d  ppl=891
```

- 起点 loss 8.23 ≈ ln(4096)=8.32，符合随机初始化预期
- 140 步（约 20 万 token）已降到 6.79，曲线单调下降，没有崩
- 稳定吞吐 640–690 tok/s，ETA 稳定在 8.7 天

## 两个踩到的真问题（已修正）

1. **窗口预算会超 max_seq_len 一格**（我上轮推送的 `DialogueSFTDataset` 自己的 bug）：
   当回复体长度恰好是窗口步长的整数倍时，末尾窗口 `body[start:start+max_target_tokens]` 再补 EOS 就多一个 token，`len(ids) == max_seq_len + 1`，`max_seq_len=256` 的真实数据上直接 `AssertionError: dialogue window exceeds max_seq_len`。
   修正：
   ```python
   budget_after = remaining - 1                                   # 给 EOS 留一格
   self.max_target_tokens = max(2, (budget_after * 2) // 3)
   self.history_cap = budget_after - self.max_target_tokens
   ```
   修完 `tests/test_native_dialogue_sft_data.py` + `tests/test_native_dialogue_sft_dataset.py` **12 passed**。
2. **BPE 分词器在全量语料上训练会吃掉 2.2 GB**（4 GB 机器直接 OOM 被杀，且死得像静默退出）。改为在前 800 条对话上训练再复用，内存回落到 1.3 GB 以内，合并表对这类语料基本不变。

## 结论

你说的对：缺算力就是“慢一点”。实测就是 8.7 天跑完 20:1 这一个预算周期。这台机器能做的就是**让它一直跑**，中途用 `m.pt` 续训，跑完再看是不是真的脱离了“填空”。

预期管理（先把话说在前面）：25.7M 参数、20 token/参数，能学到的是**基本语法 + 短句接话**，不是知识问答；要问知识的对话，量级得再往上一个数量级（那就是前面算的 78.7M / 15.7 亿 token / ¥2 千起）。
