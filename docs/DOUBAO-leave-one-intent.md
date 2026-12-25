# 留一意图实验：证明窄域探针只是 8 类填空，不是语言能力

## 结论（一句话）

训练时**彻底拿掉一个意图**，再考它在留出问法上的表现：**64 条全错（0/64），而且 64 条全部吐出了训练里见过的 7 个模版之一**。所以之前那个 76.6% 不是“理解后作答”，是“在 8 个模版里挑一个”——一旦意图不在模版集合里，模型没有任何可用通路。

## 方法

- 语料：8 个意图（greet / ask_name / ask_ability / how_are_you / thanks / bye / help_request / capability_limit），每意图一条固定回复，30 种中英文问法，352 训练 / 64 条训练时未见新问法
- 每一折：从训练集剔除该意图全部样本（剩 277 条，另切 28 条做 validation），用**完全相同**的超参训一个模型（4 层 192 维 / 1,839,936 参数 / 40 epoch / vocab 1024 / lr 3e-4），再贪婪解码该意图的留出问法
- 判定：生成的字符串是否等于该意图的参考答案；同时统计生成内容**命中训练集中哪个意图的模版**

复现：

```bash
cd <repo>
PYTHONPATH=$PWD python build/leave_one_intent.py
# 产物：build/leave-one-intent/<intent>/samples.jsonl、build/leave-one-intent/summary.json
```

## 结果

| 留出意图 | 条数 | 精确命中 | 实际吐出的模版 |
|---|---|---|---|
| ask_ability | 2 | 0/2 | capability_limit×1, ask_name×1 |
| ask_name | 7 | 0/7 | ask_ability×4, help_request×1, greet×1, bye×1 |
| bye | 7 | 0/7 | capability_limit×3, ask_name×2, thanks×1, greet×1 |
| capability_limit | 11 | 0/11 | ask_ability×4, how_are_you×4, help_request×1, greet×1, ask_name×1 |
| greet | 8 | 0/8 | how_are_you×2, ask_name×2, bye×1, capability_limit×1, thanks×1, help_request×1 |
| help_request | 9 | 0/9 | capability_limit×4, ask_name×2, thanks×1, ask_ability×1, bye×1 |
| how_are_you | 8 | 0/8 | capability_limit×3, thanks×2, greet×1, ask_ability×1, bye×1 |
| thanks | 12 | 0/12 | ask_name×3, how_are_you×3, greet×2, capability_limit×2, bye×2 |
| **合计** | **64** | **0/64 (0%)** | **64/64 命中已见模版（100%）** |

典型输出：

```
[ask_ability] 你能做什么           -> 我没有意识和感觉，只是一个按输入预测文本的小模型，也不能上网
[ask_ability] what is your job     -> My name is ADGI, the dialogue ...
[ask_name]    你叫什么名字呢       -> 我可以做简单的多轮对话、回答常见问题，并解释我自己的运行方式
[thanks]      thanks for your help -> My name is ADGI, ...
```

## 三组数字放在一起看

| 设置 | 命中 | 说明 |
|---|---|---|
| 全 8 意图训练 → 留出新问法 | 49/64 = 76.6% | 分布内 8 类分类 |
| 1-最近邻检索（char-3gram） | 40/64 = 62.5% | 不用训练的查表基线 |
| **留一意图（该意图完全未训）** | **0/64 = 0%** | **零泛化** |

76.6% 与 62.5% 只差 14pt，且都是“模版集合内选择”；一旦模版不在集合里，直接从 76.6% 掉到 0%。这三行合起来就是“填空”的完整证据链。

## 由此确立的三条评测纪律（建议写进 CI）

1. **禁止只用“分布内命中率”当能力指标。** 任何“对话能力”结论必须附**留一意图/留一任务**结果。
2. **必须带盲基线。** 至少一条不训练的方法（最近邻检索、多数类、随机模版）同集对比；模型打不过基线或只赢几个点，就不能宣称学到东西。
3. **答案空间不能是闭集模版。** 同一问题要允许多种正确说法（多参考答案 + 语义等价集合或人工评分），否则任评测都在量“分类准确率”而不是“作答质量”。

## 要真正解决，路只有两条（都不是调参）

- **路线 A：换基座。** 从一个已有的预训练小模型（哪怕 100M 级）做 SFT/适配，而不是从零训练 5M 参数。从零训练 5.48M 参数在开放域已经实测塔缩（0.40 token/参数，距 20:1 差 152 倍，生成 `我是我是我是…`）。
- **路线 B：接受“窄域分类器”的定位并明说。** 把当前系统定位成“意图分类 + 模版应答”，那 8 类就够用，但**不能对外宣称“对话能力/语言理解”**，也不能用 76.6% 当证据。

## 附：本次实验的一个副产品

留一意图的模型在所有 64 条上都稳定输出**某个已见模版**，而不是乱码或空串。说明模型学到的核心是“任何输入 → 落到 7 个模版之一”，这正是分类头的行为模式，也解释了为什么全量训练时 76.6% 里错的 23% 集中在 bye↔thanks、thanks↔help 这些语义相邻的边界上。
