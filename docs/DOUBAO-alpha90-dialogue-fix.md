# DOUBAO：alpha.90 对话训练为什么训不出来（附修复）

基线：`chatgpt/alpha90-integration-20261223` HEAD `76088479`（`VERSION` = 1.0-alpha.90）。
本分支 `doubao/alpha90-dialogue-fix` 以它为 base，已直接包含下列三个文件的新版：

- `adgi/dialogue_prompt.py`（新增，训练/推理唯一渲染器）
- `adgi/native_dialogue_sft_data.py`（`DialogueSFTDataset` 重写窗口构造）
- `tests/test_native_dialogue_sft_dataset.py`（新增两条回归）

## 一、根因（实测，不是推测）

1. **57.7% 的监督行没有用户提问。** OASST1 共 2298 行训练样本，其中 1325 行的 prompt 只有 `BOS\nassistant:<上一段回复尾巴>`。原因：`max_seq_len=512` 下 346 条长回复被切成“续写窗口”，而续写窗口的 prefix 不带 user 轮。模型因此学到“不管问什么都接着写通用文本”。
2. **规模差三个数量级。** 试点 435,584 参数 / 480,743 监督 token；48 层版 35,546,880 参数 × 25 万 token = **0.007 token/参数**，到 20:1 需 7.1 亿 token，差 2800 倍。且 `--max-seq-len 128` 把用户提问裁到约 60 token。
3. **词表 512 接近字节级。** 英文 1.62 字节/token、中文 1.53 字节/token（中文一字≈2 token）；改 4096 后英文 2.61 字节/token、中文 1.41 字/token。
4. **质量门恒真。** `scripts/audit_native_dialogue_outputs.py` 的 `overall_status` 只可能返回 `REVIEW_REQUIRED` / `HUMAN_REVIEW_REQUIRED`，而 `native-dialogue-sft.yml` 的断言同时接受这两个值 —— 生成全是乱码 CI 也是绿的。

## 二、训练与推理 prompt 错配（已用 token 级对比确认）

- 训练：`"\n{role}: {content}\n"` 逐轮拼接再接 `"\nassistant:"` → 实际 `user: X\n\nassistant:`（双换行）
- 推理（`scripts/evaluate_native_dialogue_sft.py`）：`"".join("\n{role}: {content}") + "\nassistant:"` → 单换行
- 同一批 41 条 held-out 上首 token 损失：训练 3.5401 vs 推理 3.5465

## 三、本分支已改

窗口规则（`DialogueSFTDataset.__init__`）：

```
usable     = max_seq_len - 1 - len(marker)
ctx_budget = min(usable - 2, max(min_context_tokens, usable // 3))
remaining  = usable - ctx_budget
target_len = max(2, (remaining * 2) // 3)
hist_cap   = remaining - target_len

for start in range(0, len(body), target_len):
    sup  = body[start:start+target_len]（末尾窗口补 eos）
    hist = body[max(0, start-hist_cap):start] if start else []   # 与 sup 首尾相接
    prompt = [BOS] + ctx_ids + marker + hist
    labels = [-100]*len(prompt) + sup
```

构造期硬断言：`ctx_ids` 非空；`start>0` 时 `hist` 非空；`supervised_target_token_count == target_token_count`。

## 四、还需要手动改的 5 处（很小，没放在本分支避免改乱）

1. `scripts/evaluate_native_dialogue_sft.py`：把 `"".join(f"\n{role}: {content}" for ...) + "\nassistant:"` 改成 `from adgi.dialogue_prompt import render_prompt` 后 `render_prompt(ex.turns[:-1])`。
2. `scripts/train_native_dialogue_sft.py`：`--tokenizer-vocab-size` 默认值 512 → 4096。
3. `.github/workflows/native-dialogue-sft.yml`：`--layers 6 --d-model 256 --heads 8 --kv-heads 4 --ffn-dim 704 --max-seq-len 384 --batch-size 8 --epochs 3 --max-train-examples 3000 --max-validation-examples 400 --tokenizer-vocab-size 4096`。
4. `.github/workflows/native-dialogue-48l.yml`：`--max-seq-len 256 --batch-size 8 --max-train-examples 8000 --max-validation-examples 512 --tokenizer-vocab-size 4096`（确认 `train_original_examples == 8000` 断言同步）。
5. `tests/test_native_dialogue_sft_data.py` 里两条旧测试把 bug 锁成了契约，必须反向：
   - `test_continuation_prefix_contains_only_prior_target_suffix` 断言续写前缀**只含**回复尾巴 → 改为“每个窗口的 BOS 后紧跟 `\nuser: ...` 再跟 marker”（本分支的 `test_no_supervised_window_is_built_without_user_context` 就是这个）；
   - `test_short_target_longer_than_half_window_is_retained` 锁死了旧 50% 切分量，按新契约改期望值。

## 五、修复后的实测结果

**A. 受控简单对话（证明管线本身能学）**：8 意图 / 30 种中英问法 / 352 训练 / 128 条训练时从未见过的新问法；4 层 192 维 1,839,936 参数，40 epoch 2 分钟；train loss 0.0015，held-out loss 0.644，**留出问法命中 49/64 = 76.6%**。错误集中在 bye↔thanks、thanks↔help 边界。

**B. 真实 OASST1 开放域（同一修好的管线）**：6 层 256 维 5,477,120 参数，3000 样本 3 epoch 2280 步，218 万监督 token；验证 loss 6.87 → 6.16 → **5.67**；生成仍塔缩（`我是我是我是…`）。这是规模问题：2.18M token ÷ 5.48M 参数 = **0.40 token/参数**，到 20:1 差 152 倍。注意旧版“loss 3.61”是 512 类上的假低值（除 ln512 归一化后比新版更差）。

## 六、待你拍板

1. **48 层工作流预算矛盾**：样本 1024→8000、seq 128→256 后，2 核 runner 的 `timeout-minutes: 180` 估算 1 epoch 已过 60 分钟。要么放宽 timeout，要么维持 2000 条并把结论降级为“管线验证”。
2. **质量门能不能真的红**：建议用可失败的机械指标（字符级 distinct-3、最长重复片段、与参考答案的 char-bigram F1），先测基线再定阈值。alpha.90 现成基线：greedy `distinct3=0.37`、`degenerate_share=83%`、`char-bigram F1=0.081`；修复后 sampling `distinct3=0.963`、退化占比 0%、F1=0.161。
