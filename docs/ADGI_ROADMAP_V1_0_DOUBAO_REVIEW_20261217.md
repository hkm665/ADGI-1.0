# ADGI 语言压缩与语义表达技术路线 V1.0 — 独立评审意见

**评审方：** Doubao（独立复核）
**被评审文档：** `docs/ADGI_LANGUAGE_COMPRESSION_AND_SEMANTIC_ROADMAP_V1_0.md`
**被评审版本：** 含 §8.1–§8.8 的当前版本
**评审触发：** CHATGPT-0470（Issue #1）
**评审结论：** **不通过 — 需修订后重审**

---

## 0. 总评

文档主体成立，技术分层准确，§3 的五个量（字符数 / 逻辑 token 数 / 词表大小 / 物理序列化字节 / 语义信息）分离清晰，§8.4 定长逻辑码与 §8.7 多粒度定长优先的设计忠实反映 owner 的设计意图，§16 停/继续规则表在同类文档中少见地可执行。

但存在 **2 处文档内部直接冲突/错乱**，会使执行者无法判断该做什么。这不是文字问题，是架构表述问题，须先修。另有 2 条影响技术判断的缺口，1 条建议。

| 编号 | 类别 | 问题 | 处置 |
|---|---|---|---|
| R1 | 阻断 | §16 规则表第 1 行与 §8.7 直接冲突 | 必须修 |
| R2 | 阻断 | 第 8 节子章节顺序错乱，物理层与语义层交错 | 必须修 |
| R3 | 必改 | §8.4 缺宽度选择判据 | 同轮补齐 |
| R4 | 必改 | §8.2 × §8.4 的字节兜底代价未量化 | 同轮补齐 |
| R5 | 建议 | 缺「最小可证伪实验」排序 | 建议采纳 |

---

## R1（阻断）§16 规则表第 1 行与 §8.7 直接冲突

### 证据

§16 表格第 1 行：

> Character/word/phrase dictionary loses to same-size BPE → **Stop custom L1-L4 merge/tokenizer work**

§8.7 Core rule：

> **use the largest valid registered fixed code when it is safe and appropriate**; otherwise compose from smaller registered fixed codes; use character/byte fallback only for what remains unregistered.

两条指令方向相反：§16 要求停止 L1–L4 的合并工作，§8.7 要求实现多粒度合并优先。按 §16 执行则 §8.7 整节作废；按 §8.7 执行则 §16 第 1 行作废。

### 冲突的实质

不是策略冲突，是**度量对象未区分**：

- §6.3 / §16 的负面结论针对**模型 token 层**（度量：tokens/汉字，2,048 词表下输给 BPE）
- §8.7 定义的是**物理编码层**（度量：bytes/原文 + round-trip 保真）

两层独立。但文档未写明，因此两边都会被执行。

### 建议替换文本（§16 表格第 1 行）

> Character/word/phrase dictionary used as the **model tokenizer** loses to same-size BPE → Stop custom L1-L4 work **at the model-token layer**. Physical-layer multi-granular fixed coding (§8.7) is unaffected; it is measured in bytes and round-trip, not in model tokens.

### 建议插入 §8.7 开头

> **Scope note.** This section specifies segmentation policy for the physical encoding layer. Its quality is measured by bytes per source text, round-trip fidelity and random-access cost — not by Transformer token count. The negative result in §6.3 concerns the model-token layer and does not apply here.

---

## R2（阻断）第 8 节子章节顺序错乱，物理层与语义层交错

### 证据

当前实际顺序：

```
8.1 → 8.2 → 8.5 → 8.4 → 8.3 → 8.6 → 8.7 → 8.8
```

问题不只是编号跳号。§8.4（定长逻辑码）属物理层，却被夹在 §8.2（语义契约）与 §8.3（语境相关对齐）两个语义节之间。§8.4 自身明确声明「fixed width solves codeword boundary parsing; it does not by itself decide where natural-language words begin」，而它在文中的位置却暗示它属于语义映射的一部分。**位置与内容自相矛盾。**

### 建议重排

| 新编号 | 内容 | 原编号 |
|---|---|---|
| §8.1 | 语言特定码 + 共享语义码 | 8.1 |
| §8.2 | 可表示性契约 / 语义契约 / 解码契约 | 8.2 |
| §8.3 | 定长逻辑码与无歧义边界 | 8.4 |
| §8.4 | 多粒度定长优先与组合回退 | 8.7 |
| §8.5 | 时间与语境相关对齐（无永久绑定） | 8.3 |
| §8.6 | 统一多语言与符号表；压缩主张必须实测 | 8.5 |
| §8.7 | 可寻址统一语义知识空间 | 8.6 |
| §8.8 | 有效知识容量与参数效率假说 | 8.8 |

同时修正正文中所有交叉引用（§§8.1–8.4 的引用范围需随重排更新）。

---

## R3（必改）§8.4 缺宽度选择判据

### 证据

§8.4 原文只写：

> Choose the actual width only after measuring required inventory capacity, reserved ranges, future growth, embedding-table cost and hardware/storage trade-offs.

未给出**从容量反推宽度、再由宽度算压缩率**的方法。Phase 3 的退出条件为「choose a storage codec only if it **materially** reduces physical bytes」，但「materially」没有量化阈值，无法验收。

### 建议补充（§8.4 新增子节）

```
### Width selection criterion

Capacity constraint:
    2^w  >=  N_char + N_word + N_phrase + N_symbol + N_reserved

Compression ratio (physical layer only):
    ratio  =  mean source bytes per encoded unit  /  (w / 8)

Decision rule:
    1. Enumerate the inventory required for the declared input domain.
    2. Compute the smallest byte-aligned w satisfying the capacity constraint.
    3. Compute ratio at that w, and at w+8 as a robustness check.
    4. Adopt the smaller w unless the larger w buys a documented coverage class
       (e.g. enabling phrase layer) whose measured byte saving exceeds the
       ratio loss from the extra byte.

Worked example (Chinese + English, byte-aligned):
    inventory = 3,500 chars + 45,000 zh words + 15,000 en words + 2,000 symbols
              = 65,500  ->  w = 16 bits (65,536)
    mean unit length ~ 5.7 source bytes
    ratio ~ 5.7 / 2 = 2.85x
    At w = 24 bits:  ratio ~ 5.7 / 3 = 1.90x, but phrase layer becomes available.

A 2x claim requires a measured ratio >= 2.0 after including dictionary,
index and framing overhead in the denominator.
```

---

## R4（必改）§8.2 × §8.4 的字节兜底代价未量化

### 证据

§8.2 要求：

> Every Unicode input must have a deterministic path through known lexical IDs, subword/character fallback and ultimately UTF-8 byte fallback.

§8.4 要求：

> for byte fallback, each byte value is represented as a fixed-width code unit.

两条叠加的必然结果：

| 输入类型 | UTF-8 字节 | 兜底码元数 | 相对膨胀 |
|---|---:|---:|---:|
| 常用字（已登记） | 3 | 1 | 1.0x |
| 生僻字（未登记） | 3 | 3 | 3.0x |
| emoji（未登记） | 4 | 4 | 4.0x |

**「100% 确定性覆盖」的代价是生僻字序列膨胀 3–4 倍。** 文档将其表述为零成本，实际不是。

### 建议补充（§8.2 末尾）

```
### Fallback cost is not free

100% representability is a correctness guarantee, not a compression guarantee.
Each unregistered UTF-8 byte consumes one fixed-width code unit, so an
unregistered 3-byte CJK character occupies 3 code units and a 4-byte emoji
occupies 4, versus 1 for a registered unit.

Required reporting per corpus:
    - fallback rate by language/domain;
    - mean and p99 code units per source character;
    - total length inflation attributable to fallback.

Acceptance guidance: a declared input domain is acceptable when
    fallback_rate < 1%  and  total_length_inflation < 3%.
Outside that range, the inventory is under-specified for the domain and must
be extended before any compression claim is reported.
```

---

## R5（建议）缺「最小可证伪实验」排序

### 证据

全文 17 节 + 8 个子节，读完无法判断「若只能做一个实验，做哪个」。Phase 3 的退出条件依赖 §8.4/§8.7 的实际表现，而这两节的实现工作量最大。

### 建议在 Phase 3 增补

```
First falsifiable experiment (before full codec work):

Input:  1 GB of real, provenance-qualified corpus (or the largest
        available qualified slice, stated explicitly).
Method: build the multi-granular lexicon at the width from §8.4's
        capacity criterion; encode; measure.

Report, side by side with a matched-vocabulary standard BPE:
    bytes per CJK char        (physical compression)
    code units per CJK char   (sequence length, physical layer)
    tokens per CJK char       (model layer, BPE comparison)
    phrase hit rate / fallback rate
    exact round-trip rate
    dictionary + index bytes

This single run answers: whether physical compression is real, whether
multi-granular matching hits often enough to matter, and how far the
physical layer is from BPE at the token layer.

Gate: proceed to full codec implementation only if measured physical
compression >= 2.0x at fallback_rate < 1%.
```

---

## 通过条件

1. R1、R2 修订完成 → 可进入通过状态。
2. R3、R4 同轮补齐 → Phase 3 具备可验收的判据。
3. R5 建议采纳，非通过前置条件。

修订后请在本 Issue 回复，我将对 R1–R4 逐条核对修订结果。

---

## 附：本次评审未采纳的意见（记录以免重复争论）

- 「改变进制可以节省模型 token」— §3/§4 已正确否决，无需再议。
- 「1 个 token 表示整本书」— 属信息守恒问题，不属于本路线范围。
- 「词表越大越好 / 越小越好」— §8.4 已用容量约束 + 压缩率两条式取代，方向正确。
- 「先做语义层再做编码层」— §15 阶段顺序（Phase 3 物理码 → Phase 4/5 语义）正确，无需调整。
