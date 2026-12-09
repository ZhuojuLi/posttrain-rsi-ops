---
name: root-cause-forensics
description: >-
  Evidence-first root-cause diagnosis, case-level LLM evaluation & cross-run
  discrepancy attribution, counterfactual patch verification, visual/layout
  metric forensics, renderer sandbox prototyping, false-positive calibration,
  and anti-pendulum discipline. Use when diagnosing benchmark score gaps,
  model-vs-model or cross-run differences, failing code/reasoning traces,
  agent output regressions, noisy checks, or renderer/engine quirks.
---

# Root-Cause Forensics（取证式根因定位方法论）

一句话：**先测模型真实看见的输入与渲染像素，再沿因果链找系统死锁，沙盒实测渲染怪癖，最后在真实样本集上校准阈值并防钟摆过冲。**

> 适用分工：编排与 Worker 派单见 [agentfork](../agentfork/SKILL.md)；本 Skill 专管**单次故障/退步时的深度尸检、量化定位、防过冲修复与低 Token 取证纪律**。

---

## 一、7 步取证闭环（严格按顺序，不可跳步直接拍脑袋改代码）

### Step 1 — 运行时 I/O 尸检（测“真实送进 LLM 的东西”，不靠读静态代码猜）
很多“模型不听话”其实是上游静默截断、后处理偷改、或工具报错把轮次吃光。**动代码前先跑一次合并尸检脚本**：

```bash
python3 skills/root-cause-forensics/scripts/session_autopsy.py \
  --dir <run_workspace_dir>
```

必查 4 项：
1. **静默截断**：检查所有 `read_skill` / `read_file` / `tool` 返回长度是否卡在固定上限（如 `9000`、`16000`、`20000`），或含 `truncated`/`omitted` 标记。
2. **回合账本**：统计 `authoring` vs `check/render` vs `review ceremony` vs `shell` 占比；如果 >40% 回合在修同一类告警，优先怀疑检查器误报或下游偷改。
3. **最终送入系统的真实 prompt**：必要时加 `--dump-system /tmp/sys.txt`，核对动态拼接后的真实规则是否有互相冲突的硬约束。
4. **第一处偏离**：按时间顺序找到模型第一次做出错误决策的 turn，看它那一刻的工具返回是什么，而不是只看最终报错。

### Step 2 — 标杆并排肉眼看图 + 像素物理量量化
凡涉及视觉/排版/渲染产物，**禁止只看日志或文字指标下结论**：
1. 并行 `read_file` 同时打开**标杆页**与**失败页**的真实 PNG（先总览再重点单页）。
2. 把主观感受（“闷/挤/空/重心歪/字看不清”）翻译成可计算指标，运行：

```bash
python3 skills/root-cause-forensics/scripts/visual_metrics.py \
  --per-page \
  ref='<benchmark_dir>/slide-*.png' \
  cand='<candidate_dir>/slide-*.png'
```

重点看：`ink`（墨迹占比）、`empty_cells`（30×30 空白格比例）、`lr_skew`（正文左右重心偏斜）、`quad_min` / `quad_ratio`（四象限最空角与极差，专门抓“裸字漂浮 + 大面积空洞”）、以及必要时补算前景/背景 WCAG 对比度与字号中位数分布。

### Step 3 — 沿因果链反推“系统死锁”，拒绝头疼医头
不要看到表象就往 prompt 里加一条新禁令。先画出 **上游规范 → 运行时后处理 → 检查器反馈 → 模型防御动作** 的完整因果链：
- 问自己：**如果我只改这一处，上游/下游哪条规则会把它立刻顶回去？**
- 典型闭环见 [references/case-studies.md](references/case-studies.md)（案例 1：4 环死锁如何把页面逼成满屏大字）。
- 结论原则：从**最上游的失真源**剪断，优先删冲突规则/修估算器/去静默覆写，而不是继续叠 prompt。

### Step 4 — 渲染器/外部引擎物理原型先验（Sandbox-First）
涉及 LibreOffice / OOXML / `python-pptx` / 浏览器 / 字体渲染 / 图形引擎的改动：
1. **先在临时 scratch 目录写 ≤60 行最小原型脚本**，直接驱动真实渲染器出图。
2. **`read_file` 亲眼检查原型输出图**，再把确认有效的底层写法迁入业务代码。
3. 严禁假设“XML 合法 / 库文档写了 = 渲染器会按预期画出来”（典型坑见案例 3：LibreOffice 7.3 副轴 `delete=1` 压扁折线）。

### Step 5 — 新增检查器/规则上线前的“假阳性扫描”
凡是新增或收紧 checker / lint / 布局阈值：
1. 拿手头已有的**好样例 + 坏样例**（至少各 1 组历史真实产物）跑一次离线分布扫描。
2. 确认新规则**能准确命中目标坏页，且在好样例（含标杆/过往通过 deck）上误报为 0 或极低**，再写进运行时。

### Step 6 — 防钟摆过冲铁律（反模式必配替代容器 + 真实单 Case 抽检）
连最强模型在纯靠静态推理改风格时也会钟摆过冲（案例 4）：
1. **禁令必须成对给出合法替代物**：每次删除视觉容器或写入“禁 XXX”（如禁卡片堆砌、去深色背景），必须在同一段 prompt / token 里给出**明确的合法替代视觉锚点**（如无边框 `$tint` 浅底色带、泳道底条、明确对齐网格），并确认 checker 不会误杀这个替代物。
2. **组件冒烟 ≠ 端到端通过**：凡改动 system prompt、style 规范、调色盘或 checker，**至少跑 1 个真实 LLM 端到端 case 并肉眼抽检关键页 PNG**，绝不只靠单元测试 + 单组件脚本就宣告完成。

### Step 7 — 动刀前摸清全套硬边界，交付前脚本验真
1. **开工前 1 条命令摸清约束**：冻结文件清单（如 `creation_freeze.py`）、已有测试断言（`grep` 相关 token/字段名）、prompt 字符预算上限、manifest/snapshot 同步工具（如 `verify_snapshot.py`）。
2. **输出报告前核验行号**：凡结论里引用了 `file:line`，在交付前快速核对行号与真实代码一致。

---

## 二、低消耗执行纪律（把 80 步压到 20 步以内）

深度排查贵，通常不是因为思考深，而是因为**碎片化工具调用导致上下文滚雪球**：
- **合并取证脚本**：把 4–5 项诊断（日志截断、回合账、字号分布、checker 分布、像素指标）合成 1 次 Python 执行输出，**禁止**连续 15 轮每轮只 `grep` 一个词。
- **并行读图与源码**：同一轮里并行调用多个 `read_file` 读标杆图+候选图或相邻模块，减少往返轮次。
- **单次改准再验证**：按 Step 1–5 拿到完整证据链后一次出齐最小修改，再用受控单变量复测验证归因。

---

## 三、LLM 评测与对比实验的逐题归因协议（Case-First & Counterfactual）

适用于：**模型对比（A vs B）、同模型跨人/跨脚本分歧、指标异常掉分、错题分型定靶**。严禁只看聚合分或正则桶讲故事（隔离盲测池仅统计聚合指标，逐题尸检仅限驱动池/调试集）。

### Step A — 冻结口径 + 零级基础设施体检（先锁分母、先排假错、先做白名单门控）
1. **程序化白名单隔离门控**：在遍历目录、恢复缓存或读取单题前，先用脚本校验授权题号白名单（严禁触碰盲测池）；锁定盲测仅消费授权聚合指标。
2. **冻结分母与四桶账本**：精读单题前先固定模型、模式、统计单位及配对四桶总数（`双过 / A仅对 / B仅对 / 双错`），报告逐桶列明 `应查 / 实查 / 未查`，禁止只选子集却宣称“全量覆盖”。
3. **基础设施与指标体检**：
   - **输入完整度**：多模态/纯视觉题是否 `has_image=True` 且字节非空；题干/选项是否完整（如 >10 选项 `A-Z` 是否被 `[A-J]` 截断）。
   - **生成完结度**：`finish_reason == "length"` 占比、空回复数、API 报错数、token 分布对比；代码结构统计必须用 **AST（如 `ast.Try`）** 而非子串匹配，并单列不可解析截断步。
   - **判分与环境一致性**：裁判 `unparsed` 数与裁判原文；代码题对比数据集 MD5、Python/NumPy/SciPy 版本、compat 垫片与 import 清洗；跨人分歧做双向交叉环境复评时如实记录依赖版本与时限差异。

### Step B — 按题落地可追溯 4 件套卷宗 + 哈希闭合验收
对非环境失败题与双跑分歧题按题建独立目录（`<case_dir>/<id>-<name>/`：`problem.json`、`exchanges/<step>.{request,reasoning,response}.txt`、`code/<step>.py`、`scores/<step>.json`）：
1. **归档闭合校验（禁靠前缀模糊匹配）**：用真实请求重建缓存键或严格核验 **`response → extract_code == scored_code`** 且 **`len(reasoning) == reasoning_chars`**（100% 闭合，留存校验回执）。
2. **如实标注采集边界**：若评测器仅留存尾部 `stderr`（如 `stderr[-1000:]`）或通过步骤未存 `stderr`，必须如实标明“仅有尾部/未留存”，不可误称“完整 stderr”。
3. **思维链引文规范**：允许标注“无法定位”；凡引用 `reasoning_content` 原文必带 `file:line`（或字符偏移），任何删节须标 `[...]`，并分列「可观察原话 / 后续自纠 / 最终落码路径」，避免臆测动机。

### Step C — 逐题精读归因 + 多步任务“剥洋葱”查清下游独立错
- **冻结范围内失败/分歧总数 ≤ 30 题**：逐题全量精读并给出精确到归档 `.py` 真实行号/公式/形状的失败现象（禁止把拼接卷宗行号误作归档代码行号）。
- **冻结范围内 > 30 题**：按四桶及学科/题型分层抽检（每桶 ≥ 5–10 题，不足则全读），逐桶报告覆盖率与未查清单。
- **多步链式任务“剥洋葱”**：修通 `first_fail_step` 后顺链验证全部下游步骤；若下游仍挂，继续定位并单独干预；链尾仍开放未全通者必须单列剩余失败用例数，且不得把原本已通过的步骤计入补丁新增翻转。

### Step D — 四级反事实证真（严禁把局部验证/外推混作整步全过）
对代码/接口/环境/格式类假设在临时脚本中做最小单变量改动并实跑官方单测，强制按 4 级标注证据强度（并给出改前→改后通过用例数）：
- **L1（失败已复现）**：原代码在指定环境下复现原始报错/断言失败；
- **L2（局部机制已验）**：局部指标/单个用例翻转或短跑耗时外推成立，但整步未全过（如 `0/3 → 1/3` 或 `80.7` 短跑外推）；
- **L3（整步全用例 PASS）**：单变量干预使该步官方全部用例翻转（如 `1/3 → 3/3`、`1/7 → 7/7`）；
- **L4（整题全步 PASS）**：该步及所有下游步骤官方用例全部通过。

### Step E — 证据分级交付（结论与猜测物理隔离）
输出归因报告时强制分成两块：
1. **已证真根因**：每条必带「具体题号 + 归档 `file:line` 摘录 + 明确的 L1–L4 等级与改前→改后用例数」；
2. **待验证假设与未覆盲点**：凡尚未逐题读完、尚未全用例证真、或尚未跑受控实验的推测与未查桶，必须单列并注明下一步验证命令，严禁写成确定结论或直接外推硬性 SFT 清洗配比。

---

## 四、配套工具与案例

| 文件 | 用途 |
|---|---|
| [scripts/session_autopsy.py](scripts/session_autopsy.py) | 一键尸检 `session.json` + `run.log`：真实 prompt/tool 长度、静默截断探测、回合分类账 |
| [scripts/visual_metrics.py](scripts/visual_metrics.py) | 渲染图像素量化：墨迹占比、空白格、左右重心偏斜、四象限空洞异常页定位 |
| [references/case-studies.md](references/case-studies.md) | 4 个真实实战案例（4 环死锁、9000 字截断、LibreOffice 副轴怪癖、v4.2 钟摆过冲） |
