# ADGI 1.0-alpha.87

**自主认知结构的可识别性与开放形式生成**

裁决：`IDENTIFIABILITY_SUPPORTED_FORM_GENERATION_NOT_ESTABLISHED`

六门验收 6/6；902 项单测 / 60 项集成验收；本仓库保存本版新增的六个模块、测试、运行脚本与两份交付文档。

---

## 本版做了什么

| 模块 | 作用 |
|---|---|
| `adgi/acs/space87.py` | 七个结构族的声明式语法（`lc` / `lc_mediator` / `latent_proxy_x2` / `chain` / `single` / `xor` / `independent` / `threshold`），每个结构同时实现 `predict_obs()` 与 `predict_do()`；`stable_seed` 用 SHA-256 派生种子，不用 `hash()` |
| `adgi/acs/infer87.py` | 存活集合 + 五状态机（`IDENTIFIED` / `UNDERDETERMINED` / `MODEL_INCOMPLETE` / `CONTRADICTED` / `INSUFFICIENT_EVIDENCE`）；`IDENTIFIED` 以结构计数而非行为计数 |
| `adgi/acs/attrib87.py` | 五段归因：`REQUESTED → ACKNOWLEDGED → APPLIED → EFFECT_OBSERVED → CAUSALLY_ATTRIBUTED`；代码里硬写 `batch_agreement_used = False` |
| `adgi/acs/verify87.py` | 七类检验（均值、二阶矩、协方差、八格全表、对称性、条件独立、时间分段）+ 功效地板测量 |
| `adgi/acs/engine87.py` | 六个任务（A 可分离 / B 仅观测 / C 等价 / D 不一致 / E 不足 / F 正向）+ 七个归因试验 |
| `adgi/acs/gates87.py` | G1–G6 与预注册声明（含四条声明式限制） |
| `tests/test_alpha87.py` | 27 项单测 |
| `scripts/run_alpha87.py` | 一条命令重算报告与六门 |

两份文档：`ADGI_ALPHA87_REPORT.md`（完整验收报告）、`ADGI-alpha87改动说明-它不再随便挑一个解释但它还没学会发明语法.md`。

## 这个仓库里**没有**什么

本仓库是 alpha.87 的**增量**，不是可独立运行的完整包。以下内容在完整的发布 zip 里，未提交到仓库（体积或二进制原因）：

- 基线代码：`adgi/acs/protocol.py`、`adgi/acs/runner.py`、`adgi/system_validation.py` 以及 alpha.81–86.1 的其余模块
- 全量数据与产物：`examples/`（约 9.5 MB）、`artifacts/`（约 4.8 MB，含 `alpha87_report.json`）
- 完整工程包：`adgi_1_0_alpha_87.zip`，664 个条目 / 1,990,251 字节 / SHA-256 `f966d868a7ced27d3d4dd021728029ea88addf64c920afd228f69328afabb272`

因此，**在本仓库里直接跑测试会因缺少基线模块而失败**。复现请在完整包解压后的目录里执行下节命令。

## 复现

```
python3 -m unittest discover -s tests -q                 # 902 passed
python3 -m adgi.system_validation --project-root .       # 60 passed
python3 scripts/run_alpha87.py                          # gates 6/6，输出 report digest
python3 -m compileall -q adgi tests scripts
sh test_all.sh
```

`scripts/run_alpha87.py` 会在 `artifacts/alpha87_report.json` 里重算入参；完整包中该文件 SHA-256 为 `7e89755258d61b3f4c55f732bc0620809e376069211964c018f66cb63bc729d7`，六门摘要为 `c094e30765e4e90ca2cbfee36e2cb5feccc91771dbb65d6cb8c745032e370a3f`，G6 子进程摘要为 `cd81b6f1c0bfa87db89d730f49d840f8aa568747d3a983a4c4f43f1cfe348d64`。

## 关键数字

- 任务状态（8 种子）：A 0.875、B 0.875、C 1.000、D 1.000、E 1.000、F 1.000；单点基线硬错误率 1.000
- 验证器（新电池 / 旧均值）：XOR 型错误 1.000 / 0.000；三阶交互 1.000 / 0.000；假阳性 0.000
- 验证器地板（如实保留）：均值位移 0.0167 → 0.625；机制中途改变 0.0144 → 0.875
- 归因七试验 21/21 落位；`batch_agreement=True` 不参与判定

## 声明式限制

1. 结构语法由设计者给定，不声称自主生成形式（`autonomous_form_generation = NOT_ESTABLISHED`）
2. 所有干预均为模拟，执行器 / 分配器 / 环境是同一个程序
3. 任务、阈值、期望状态同一作者：机制证据，不是体制独立（`author_independence = False`）
4. `MODEL_INCOMPLETE` 已实现并单测，但没有任何任务触发它（k≤3 潜类可模仿任意八格表）

反向证伪八条（两次过度否定、死状态、验证器地板、归因模拟、形式生成未实现、外部独立性为零、无成本维度、跨机制泛化未做）均保留在报告第 6 节。
