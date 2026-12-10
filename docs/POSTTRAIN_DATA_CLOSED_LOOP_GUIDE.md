# 通俗详解版：大模型后训练数据自动化闭环三件套与预期收益指南

面向长思考大模型（Thinking LLM / VLM）的后训练（Thinking SFT + RLVR 可验证强化学习），最常见、也最昂贵的失败并不是“训练框架跑不起来”，而是**喂进去的数据看似干净、实则暗藏系统性毒害**：野生题库近半数参考答案本身有错、给模型看答案补写思维链导致“假装推导”、单测太水连 `return None` 都能过、选择题瞎蒙对 1 次就被当成强化学习好题、预处理脚本静默把长 `<think>` 抹成空壳……

本文用最直观的工程语言，带你一次看懂本仓库沉淀的 **大模型后训练数据自动化闭环三件套** 的分工逻辑、核心防雷机制与实测预期收益：

- [**`code-corpus-sft-refinery`**](../skills/code-corpus-sft-refinery/SKILL.md) —— 存量矿山精炼与超难盲区抢救厂
- [**`exec-assert-code-synth`**](../skills/exec-assert-code-synth/SKILL.md) —— 自带“电子标准秤”的新题与单测造题厂
- [**`posttrain-closed-loop`**](../skills/posttrain-closed-loop/SKILL.md) —— 跨领域与多模态自动化分拣总控枢纽

---

## 一、一张图看懂：为什么要拆成“三座协同工厂”？

你可以把大模型后训练的数据供给想象成**给一位冲刺竞赛金牌的尖子生编写教材与真题集**。不同的原料来源和学科形态，需要三套职责正交、首尾咬合的自动化产线：

```mermaid
flowchart TD
  subgraph S1["工厂 1 · code-corpus-sft-refinery（存量矿山精炼与盲区抢救厂）"]
    A1["10K-100K 杂乱存量代码题库<br/>沙盒跑通清洗 + 裁除合成器前言"] --> A2["学生 1x 流式扫题 + 多模型关思考筛毒<br/>强教师物理闭卷高思考蒸馏"]
    A2 --> A3["三分流门控：干净可训主库<br/>品牌词零 Hint 重采池 · 双错硬骨头池"]
    A3 --> A4["Arm A v2 去粉红大象中性科学原理卡<br/>学生闭卷 Pass@4 + 剥卡过 6 道硬门控"]
  end

  subgraph S2["工厂 2 · exec-assert-code-synth（自验证新题与单测造题厂）"]
    B1["验证种子演化 50% + 30 个科研库专题 50%<br/>XML 四标签同时造题 + 参考解 + >=6 条 assert"] --> B2["AST 空壳突变反注水门禁<br/>return None 必须挂 + 2 轮报错自修"]
    B2 --> B3["物理剥离单测闭卷蒸馏 + 65K 四象限定标<br/>存量 Pass@4 脆弱题深挖与回放隔离"]
    B3 --> B4["5:1 监督 Token 保基座混配<br/>同目录 uuid 对齐 dataset + verifier.py"]
  end

  subgraph S3["总控枢纽 · posttrain-closed-loop（跨领域与多模态自动化闭环）"]
    C0["Stage 0 · decontaminate_v2.py 防污染防火墙<br/>豁免矩阵/import 误报 · 原生解析多模态块 · 冻结 Proxy-Dev"] --> C05["Stage 0.5 · 沙盒静态预筛 + ppl_anomaly_prescreen.py<br/>带思考零生成 PPL 二维分桶选样排雷（绝不一刀切删短答）"]
    C05 --> C1["Stage 1/2 · 去图盲测筛捷径 + 选择题剥选项升维<br/>typed_verifier.py 十类规则/CAS/Rubric + <1% 负对照"]
    C1 --> C15["Stage 2.5 · universal_taxonomy_mapper.py 三轴多标签归因<br/>C1..C6 原子能力 × 学科/模态 × M1..M4 (0.0pp 顺序零漂移)"]
    C15 --> C2["Stage 3 · partition_and_d2_curate.py 崩溃自愈分流<br/>k=16 二项检验去猜中 · UUID 哈希零重叠切分"]
    C2 -->|"4/4 简单题 <=10%"| C3["D² 向量多样性压舱石<br/>TV < 0.043 + SHA256 回放锁死"]
    C2 -->|"1-3/4 黄金边界题"| C4["50% 最短自洽原生轨迹进 SFT<br/>50% 零重叠高方差题池进 RLVR<br/>同题截断废片零成本配 Stop-DPO"]
    C2 -->|"0/4 全错死区题"| C5["强教师闭卷盲解清毒 (断网则零自偏见隔离)<br/>Arm A v2 原理卡 + 4 层零痕迹门禁 & Stop-DPO"]
    C3 --> C6["swift_prep_and_audit.py 训前保命闸<br/>65K 安全思考上限 · NFC · 禁裸短答 PPL 误杀"]
    C4 --> C6
    C5 --> C6
  end

  A4 -->|"汇入代码高难 SFT 池"| C0
  B4 -->|"汇入带单测 SFT/RLVR 池"| C0
```

| 组件 Skill | 一句话通俗定位 | 解决什么痛点？ | 核心交付物 |
| :--- | :--- | :--- | :--- |
| [**`code-corpus-sft-refinery`**](../skills/code-corpus-sft-refinery/SKILL.md) | **老矿精炼与绝症抢救厂** | 手头有几万道开源/合成老代码题，但参考代码近半有 Bug、题面带合成废话、还有一批“学生和强老师都做不对”的硬骨头。 | 经真 Tokenizer 核验的纯净 Thinking SFT 主集 + 品牌词回收样本 + 6 门控零泄密双错抢救集 |
| [**`exec-assert-code-synth`**](../skills/exec-assert-code-synth/SKILL.md) | **自带电子秤的新题造题厂** | 老题库挖干了、稀缺科学计算库覆盖不足，且不想要“大模型裁判看心情打分”的噪声，想要 100% 确定性的代码单测。 | 良率 ~49.5% 的可执行 `assert` 新题库 + `5:1` 混配训练集 + 同目录模块隔离 `verifier.py` |
| [**`posttrain-closed-loop`**](../skills/posttrain-closed-loop/SKILL.md) | **跨学科与多模态分拣总控** | 扩展到数理化生、人文高难推理（HLE）、多模态读图、代码与 Agent 后，如何统一跨赛道能力坐标、防单标签顺序偏置、防剥卡痕迹残留、防 SFT 与 RLVR 撞题、防预处理毁掉思维链？ | 零重叠 `dataset_sft` + 高方差 `dataset_rlvr` + 零成本 `stop_dpo_pairs` + `C1..C6 × 学科 × M1..M4` 三视图诊断报告 + `<1%` 误放率 `typed_verifier` |

---

## 二、七大核心机制通俗拆解：普通流水线踩了什么坑，我们怎么根治？

### 1. 为什么严禁“喂标准答案让模型补写思考过程”？—— 揭秘自偏见、事后提纲与“粉红大象效应”

遇到学生模型和教师模型都做错的超难题（`0/4` 死区），最容易想到的捷径是：**把参考答案塞给模型，让它“假装没看过答案，倒推一段完整的解题思考过程”（即 Raw-Label 重写 / Arm B）**。实测证明，这条捷径有三重致命毒性：

1. **76% 的“顺杆爬”自偏见（Self-Bias）**：在社区爬取的科研/多模态题库里，约 **33%** 的所谓“金标答案”本身就是错的；在代码双错池里，原参考 `label.py` 有 Bug 或与题面冲突的比例更高达 **77.5%（193/249）**！一旦把错答案或候选解喂给大模型裁判/生成器，模型会有高达 **76%（31/41）** 的概率强行编造理由替错答案圆场，把毒知识写进权重。
2. **思考链塌缩 -98% 与结构抄袭**：模型看到现成答案后根本不会做真实推导，`<think>` 中位长度从正常的 `17,677` token 暴跌至 **`325` token（塌缩 -98%）**，变成 5 行事后诸葛亮提纲；**80%** 的样本在 `<think>` 第一句直接说漏嘴（`"The user wants me to reconstruct a clean, complete..."`），连参考代码独有的内部局部变量名都原封不动抄进思维链，代码 AST 结构相似度飙升 **4～5.3 倍**。
3. **“粉红大象效应”（Arm A v1 的教训）**：就像心理学里对人说“接下来的 1 分钟里千万别想一只粉红色的大象”，人脑子里就全是粉红大象一样——当我们在提示词里给模型几条解题提示，并严令 `"Internalize silently; NEVER mention these hints"` 时，长思考模型反而在 `<think>` 开头反复念叨 `"Need ensure no mention hints. The pitfall says..."`，导致 **80%** 的原本做对样本因机械泄密报废！

> **我们的根治方案（Arm A v2 中性原理卡 + 四层“去脚手架零痕迹”门禁 + 断网零自偏见降级协议）**：
> - **第一步（闭卷盲解清毒 & 外网中断“零自偏见降级隔离协议”）**：先让跨家族强教师**不看参考答案闭卷盲解**（先把 ~33%–77.5% 的错标烂题清出队伍）。若外部教师 API 网络中断而本地 GPU 集群在线，**严禁退化为让学生模型去“确认给定金标”（76% 自偏见红线）**：仅对已预验真金标池运行零泄露闭卷抢救，将未独立盲验的 `0/k` 题目自动分流至 `pending_blind_teacher_quarantine.jsonl` 隔离待验；同时将重负载作业拆为 `--phase gpu`（纯推理落盘后立即清退专属 GPU 并校验 `0 MiB` 零残留）与 `--phase cpu-judge`（离线判分与门禁审计），杜绝判分阶段空占显卡。
> - **第二步（去粉红大象中性规格卡）**：只针对模型真正卡壳的物理/数学约定或读图盲点，改写成 **3–5 条纯正向、读起来就像原题自带补充说明的技术规格**——硬正则拦截一切 `hint / note / avoid / mistake / never mention / reference / label` 等禁词，严禁出现任何代码片段或原题未给的魔法小数；
> - **第三步（闭卷真推导 + 撕掉拐杖过 6 门控 & `scaffold_hygiene_and_stop_dpo.py` 四层去脚手架零痕迹门禁）**：学生模型用 100% 线上生产 System Prompt 闭卷 `Pass@4` 独立推导出答案；**入库保存时物理撕掉临时规格卡**（`user` 只留纯净原题）。代码题通过沙盒/禁网/AST 非克隆/跨家族纯原题盲审/Oracle 等 6 道硬门控；跨学科与多模态抢救题额外强制通过 **四层确定性零痕迹门禁（`audit-rescued`）**（HLE 实战初版 29 条抢救样本靠该四层门禁精准揪出 8 条隐蔽变体痕迹与浅思考漂移）：
>   1. **题干未出现词阻断**：原题干不含 `hint / spec / note` 时，严禁 `<think>` 或正文出现该类词及 `developer said / in thinker`；
>   2. **剥离规格卡 4-gram 原文反查与归因阻断**：对被剥离的 `spec_bullets` 全量建 4-gram 索引，拦截 `<think>` 逐字复述原理卡或出现 `"the prompt says/states/includes"`、`"provided text in the prompt"` 等题干归因穿帮；
>   3. **变体背景致谢话术拦截**：正则拦截 `"(?:they've|user has|you've) provided ... (?:statements|points|outline|context|sentences)"`、`"key statements that outline"` 等暴露曾看过额外提纲的改写话术；
>   4. **最低思考深度地板 + 开放 Rubric 核心专有名词锚定**：`0/k` 抢救题强制 `thinking_tokens >= 500`（防止把原理卡当现成提纲直接默写短正文），且对 `atomic_rubric` 开放简答题强制核验金标核心领域专有名词出现在回答中（防止把 `epilimnion / hypolimnion` 偷换成泛化词 `water / sediment` 擦边混过）；若同题 `Pass@k` 存在完全干净的通过兄弟轨迹，自动执行 **Sibling-Rollout Auto-Swap** 无损替换！
> - **实测战果**：代码双错超难题零泄密纯洁入库 **`30/42（71.4%）`**（是 Arm A v1 的 **4.2 倍**），`<think>` 均值自然收敛至精悍的 `2,784` token，AST 相似度仅 `0.064`（零抄袭）；跨学科 HLE 抢救样本实现 `100%` 剥卡零痕迹与深推导自洽。

---

### 2. 怎么防止“水货单测”和“宽纵裁判”放进假答案？—— AST 空壳突变 + `< 1%` 负对照双保险

自动化闭环靠校验器（Verifier）取代人工打分。如果这杆“电子秤”本身不准，整个强化学习（RLVR）就会迅速学会钻空子（Reward Hacking）：

- **代码侧的“反水货单测”三板斧（`exec-assert-code-synth`）**：
  1. **禁口算魔法小数 + AST 空壳突变门禁（Stub-Mutation Gate）**：大模型拍脑袋心算浮点数写出的 `assert f(3) == 1.4285` 往往自己都算错（初生代码沙盒首遍失败率约 75%），或者反过来只写 `assert isinstance(res, float)` 这种废话单测。我们强制要求围绕**守恒律、解析极限、对称性、小规模精确解交叉核验**编写 `>= 6` 条 `assert`（实测中位 `19` 条），并且自动用 AST 把参考解所有函数体掏空改成 **`return None`** 再跑一遍单测——**空壳代码如果不挂，说明单测注水，当场淘汰！** 再配合 2 轮精准报错回传自修，端到端有效造题良率稳定翻倍至 **`57.2%–57.3%`**（蒸馏后净入库产率 **`~49.5%`**，而传统老题库清洗仅 `5.9%`）。
  2. **模块命名空间隔离（`__name__ = "candidate_solution"`）**：很多优秀模型写完函数后，习惯在末尾加一段 `if __name__ == "__main__":` 自测小例子。如果校验器偷懒用字符串拼接把候选代码当 `__main__` 执行，模型自写的演示代码一旦条件苛刻报错，连官方单测都没跑到就被冤杀！在 20 道跨家族盲测题上，仅把加载方式改为模块命名空间隔离后执行官方 `test_suite`，通过率当场从 **`18/20（90%）` 恢复至 `20/20（100%）`**。
  3. **保留报错尾巴 `err[-800:]`**：Python 报错堆栈（Traceback）最顶上是外层调用，**真正的 `AssertionError` 永远在最末尾**。深度递归或科学计算报错动辄超过 1,500 字符，旧写法 `err[:600]` 头截断会把真正的死因切掉，`verifier_template.py` 统一保留尾部 `err[-800:]`。
- **全学科侧的“换答案负对照”测试（`typed_verifier.py --neg-control`）**：
  - `typed_verifier.py` 覆盖单选 `mcq`、精确计数 `integer`、带量程/读图容差的 `numeric`（默认 `2%`、坐标轴量程 `3%`、图表读数 `5%`）、LaTeX 常量表达式 `numeric_expr`、代数符号等价 `symbolic_cas`（SymPy + AST 多点采样双轨）、有序 `tuple`、无序 `set`、序列 `sequence`、带否定词保护的短文本 `short_str`（绝不把 `"no pneumonia"` 误判成匹配 `"pneumonia"`！）以及结构化加权采分点 `atomic_rubric`。
  - **负对照铁律**：任何题库入池前，自动把同一题型里**别的题目的标准答案换过来假装作答**（Sibling-Gold Swap）。如果换了错答案还能蒙混过关的比例 **`>= 1.0%`**，直接拦截修规则，绝不带病进 RLVR！

---

### 3. 防捷径与防泄题双门神：去图盲测、选择题剥选项与“零矩阵误报”多模态去污

1. **多模态“遮图盲测”筛掉假看图题**：给多模态模型喂图文题前，先把图片抽走、只喂文字跑 1 轮。如果模型不看图光靠学科常识就能做对（`dropped_text_shortcut`），说明这道题根本练不到视觉感知，直接剔除！
2. **选择题“剥壳升维”治好排除法依赖**：计算题和唯一实体题一旦带了 ABCD 四个选项，模型很容易在最后一步符号错了或单位漏了时靠“看哪个选项最像”蒙对，导致一上开放简答榜单就出现 **`-15.7%` 准确率断崖**。我们在 Stage 1 直接剥离这类题目的选项，强制升维成开放简答题训练真功夫。
3. **修补版防污染防火墙（`decontaminate_v2.py`）**：
   - 传统 13-gram 字符串去污有两个隐蔽 Bug：① 把 `np.array([[0, 1, 1, 0, ...]])` 剥掉标点后变成 `0 1 1 0...` 13 个数字，或把标准 `import pandas as pd import numpy as np...` 当成跟评测集撞题——在 `5,479` 道干净科研代码题上抓出的 `52` 条“污染”经逐题核查 **100% 全是误杀**；② 遇到多模态 OpenAI/Anthropic 列表格式 `content: [{"type": "image_url", ...}, {"type": "text", ...}]` 时，因为只判断 `isinstance(content, str)` 而**整条漏扫**！
   - `decontaminate_v2.py` 递归解析多模态文本块（跳过 Base64 图片载荷），对低熵纯数字/单字符公式（`>= 70%` 数学符号）与 Python 标准 `import` 头精准豁免（误报从 **`52 -> 0`**），同时用 `exact + 13-gram + 8-gram (>=0.55)` 三层拦截改写泄题。

---

### 4. 因材施教的零重叠分流器：为什么选择题必须测 16 次？SFT 和 RLVR 为什么绝不能撞题？

拿到干净好题后，我们先用目标学生模型的官方满血解码配置（64K–81K 上限，严禁用 32K 截断制造假错题）摸底采样，再由 `partition_and_d2_curate.py` 自动分班：

- **为什么保留的选择题必须补到 `k=16` 次采样做二项检验？**
  - 一道 4 选 1 选择题，就算模型完全不会、纯靠掷骰子瞎蒙，连蒙 4 次至少蒙对 1 次的概率也高达 **`1 - (3/4)^4 = 68.4%`**！如果按 `Pass@4 >= 1` 就放进 RLVR 或抽正确轨迹进 SFT，近七成瞎蒙题会混进训练集。升级为 **`k=16` 次采样 + 精确二项分布上尾检验（`p < 0.10`，4 选 1 至少答对 `8/16` 次，`p = 0.027`）**，才能把纯运气题干净挡在门外。
- **四档能力带怎么各司其职（且 `SFT ∩ RLVR = ∅` 严格零重叠）？**

| 学生摸底成绩 | 代表的能力状态 | 自动化去向与为什么这么设计？ |
| :--- | :--- | :--- |
| **`4/4` 全对**<br>（舒适区） | 已经熟练掌握 | **不海量堆砌！** 仅按 SFT 主池 `<= 10%` 上限，经 **D² 向量多样性核心集采样**留下代表性最广的少量样本做“防遗忘压舱石”，其余丢弃省算力。 |
| **`1–3/4` 有对有错**<br>（最近发展区 ZPD） | 临门一脚，思路时通时断 | **最珍贵的黄金带！按 `uuid` SHA256 哈希 50 / 50 严格对半切开（零重叠）**：<br>• **SFT 半池**：挑出最短、无元泄密、且**思考末尾结论与最终答案完全一致**（严防心里推导出 A 却框选 B）的原生正确轨迹巩固稳定性；<br>• **RLVR 半池**：绝不在 SFT 里剧透！留给 GRPO/RLVR 训练，因为同题采样既有 `+1` 又有 `0`，组内优势函数方差最大、强化梯度最饱满。 |
| **`0/4` 全错**<br>（硬盲区死区） | 知识缺失或完全走偏 | **绝不直接丢进 RLVR**（抽 8 次全 0 分 = 优势为 0 = 零梯度白烧 GPU）！送入 **`0/4` 抢救队列**：强教师闭卷盲解清毒 → Arm A v2 中性原理卡/视觉读图清单引导 → 剥卡严审并入 SFT，帮模型先“学会概念”，下一轮自然进入 `1–3/4` 强化区！ |
| **存量 1× 答对但 `Pass@4` 翻车** | 表面答对、实则脆弱 | `mine_stock_zpd_tracks.py` 从首遍答对池中揪出 **`27.9%`** 补跑 3 轮会崩的脆弱题，转由强教师高思考蒸馏加固，并**永久踢出学生自回放池**，防止把侥幸脆弱推理固化进权重。 |

- **D² 多样性采样与崩溃自愈锁**：抽核心集时不靠拍脑袋随机抽，而是把题目转为 TF-IDF / Embedding 向量，按 k-means++ `D²` 距离优先挑选覆盖不同细分题型的代表点，自动审计隐藏属性总变差漂移 **`TV < 0.043`**（硬红线 `< 0.05`）并生成 SHA256 `replay_manifest.json` 保证 100% 可重放；所有落盘流均加 `fcntl.flock` 排他锁，进程意外中断重启时自动 `truncate()` 削掉半行残尾续跑。

---

### 5. Stage 0.5 预筛与训前保命闸：“PPL 只做二维分桶选样排雷，绝不一刀切误杀短答案” + 拦住 2048 静默抹空思维链

面对几十万条没有现成沙盒单测的存量 SFT 语料或多轮工具轨迹，很多人会想到用**困惑度（PPL）**来挑脏数据，也有很多旧预处理脚本直接在入训前做截断和 PPL 降权。我们在 9.96 万条真实样本上踩过完整的坑，并固化出 **“正面善用 + 负面严防”** 的双端方案（`ppl_anomaly_prescreen.py` + `swift_prep_and_audit.py`）：

1. **为什么“一刀切按裸答案 PPL 删题或打折”是大灾难？**
   - 如果把 `<think>` 剥掉、只测模型冷输出最终答案的 PPL，一旦看到 `PPL > 2.0` 就自动删题或把训练 loss 打 3 折：**99,631 条样本实证显示，裸答案 PPL 与五维真实质量几乎不相关（`Spearman = -0.11`），却与答案长度呈极强负相关（`Spearman = -0.707, p = 0`）**！
   - 原因很直观：像 `\boxed{7}` 或 `((7))` 这样只有 3 个 token 的满分数学答案，没有长句铺垫去摊薄首 token 概率，裸测 PPL 高达 **`679.32`**——一刀切阈值会冤枉 **50.6%** 的五项满分理科题与 **95.2%** 的 1–10 token 精炼短答案，逼着模型越训越啰嗦！此外，旧工具靠“原始文件行号相等（`score.line == original.line`）”去关联过滤后的子集，还会静默丢掉 `99.9%`（`99,630 / 99,632`）的分数。
2. **Stage 0.5 正确打开方式：沙盒静态预筛优先 + 带思考上下文的二维分桶零生成 PPL 排雷（`ppl_anomaly_prescreen.py`）**
   - **能跑沙盒的先跑沙盒**：凡带参考代码或单测的题目，一律先过离线沙盒静态预筛（`validate_code_corpus.py` / `verifier_template.py`），直接用执行结果说话。
   - **无沙盒语料用零生成 PPL 做“分桶排雷探照灯”（绝不做自动铡刀）**：
     - **带思考打分 + 字符边界对齐（`score`）**：调用 `/v1/completions`（`max_tokens=1, prompt_logprobs=0`，零生成极高吞吐），默认开启 `--include-thinking`——**让最终答案条件化在完整 `<think>...</think>` 推理链之后算概率**（而不是冷算裸答案！），并用 `offset_mapping` 精确对齐答案字符边界防 BPE 粘连漂移；
     - **纯 `uuid` 关联 + `(turn_type × length_bucket)` 六宫格分桶选样（`select` & `context`）**：彻底抛弃脆弱的行号匹配，按全局唯一 `uuid` 关联；先按 **回合类型（`tool_call` 工具调用 vs `assistant_text` 文本回答）× 答案长度桶（`short_<=16tok` 短答 / `medium_17_256tok` 中答 / `long_>256tok` 长答）** 拆成 6 个独立方阵，只在**同长度、同类型的公平赛道内部**挑出 Top `1%` 高 `log_ppl` 异常样本（比如混入乱码、工具 JSON 损坏、答非所问），再分页拉取完整上下文做有据可查的 `ok | issue | uncertain` 人工/Agent 复核——**PPL 只负责把最可疑的 1% 递到显微镜下，绝不凭分数自动误杀任何一个简明短答案！**
3. **Stage 5 训前保命闸：拦住 `max_thinking_tokens: 2048` 静默把整库 `<think>` 抹成空壳（`swift_prep_and_audit.py`）**
   - 许多旧版 SFT 转换脚本默认开了 `max_thinking_tokens=2048` + `show_overlong_thinking=False`。而现代推理模型在科研代码与高难理科题上的正常思维链普遍在 `8K–35K` token——旧脚本既不报错也不淘汰，而是**静默把所有超 2048 的思维链替换成空标签 `<think>\n\n</think>` 且关掉 loss**（实测抽检 10/10 条 100% 被抹空！），外加遇到缺 `"tools"` 键的数据直接报 `KeyError: 'tools'` 崩盘。
   - `swift_prep_and_audit.py` 强制 `max_thinking_tokens >= 4096`（默认 **`65536`**），超长样本显式执行 `--overlong-policy {error,drop,flag}`（绝不造假空 `<think>`），默认关闭裸短答 PPL 降权并设硬拦截保护，自动做 Unicode `NFC` 归一化，安全补齐 `tools: "[]"`，并硬核验 `train` 与 `val` 之间 `uuid`、问题 SHA256、答案 SHA256 **三项重叠全为 0**。

---

### 6. 告别“各榜单鸡同鸭讲”与“单标签顺序偏置陷阱”：2026 H2 三轴多标签跨基准能力坐标体系（`C1..C6 × 学科/模态 × M1..M4`）与零成本 `Stop-DPO` 配对

当团队同时推进代码、多模态图表/3D、HLE 前沿理医文与多轮工具 Agent 时，传统分类法有两个顽疾：① 各评测集报出的错因五花八门（`AssertionError`、`axis_misread`、`unparsed`、`tool_retry`）导致数据处方各自为政；② 传统 `if bucket_1 ... elif bucket_2 ...` **顺序单标签瀑布流存在高达 `~30pp–50pp` 的评估顺序漂移陷阱**（`arXiv:2611.13140`：一道既看错图又算错积分的复合错题，谁排在 `if` 前面就全算谁的，调换分类顺序各桶占比剧烈摇摆！）。

`universal_taxonomy_mapper.py` 升级为 **2026 H2 三轴正交多标签能力坐标体系**（同时向后兼容 `B1..B7 + B0` 单标签汇总）：对每道有效错题**独立并行检测全部 6 大原子能力（`C1..C6`）**，在 14 组分类顺序随机置换审计下实现 **`0.00pp` 零漂移**（同批 `581` 题传统单标签瀑布流漂移高达 `29.9pp`！），并一键输出 **View 1（`6×6` 能力共现矩阵）+ View 2（`C1..C6 × 5 大学科` 跨基准共振热力图）+ View 3（Top-ROI 焦点单元 L2 下钻造数配方）**：

| Axis 1 通用原子能力（`C1..C6` 并行多标签） | 通俗能力定义（跨代码 / 视觉 / HLE / Agent 统一坐标） | 1-to-1 绑定自动化后训练处方 | `581` 题跨基准实测命中率与高频共现（`HLE-561` + `SciCode-20`） |
| :--- | :--- | :--- | :--- |
| **`C1_perception_and_grounding`** | **感知与输入保真**（定量读图/多图关联、长题干约束提取、抗常识覆盖、读取工具 `stderr`） | `strip_text_shortcut_and_enforce_visual_or_prompt_evidence_inventory_sft` | `11.7%`（高频与推理共现 `C1 × C4 = 44`，揭示“读图+推导”复合短板） |
| **`C2_domain_knowledge`** | **领域硬知识**（博士级概念定理、专业符号识别、科学计算库 API 约定） | `grounded_domain_corpus_or_neutral_spec_coldstart_sft` | `7.1%`（`<5K` tok 快速知识盲区 + `scipy` API 参数约定） |
| **`C3_formalization_and_decomposition`** | **形式化建模与拆解**（把自然语言/图形转化为控制方程、算法骨架与子问题拆解） | `arm_a_v2_modeling_skeleton_sft_and_subproblem_decomposition` | **`25.5%`**（高频共现 `C3 × C4 = 142`，建模与多跳推导强耦合） |
| **`C4_reasoning_and_quantitative_precision`** | **多步推理与定量精确**（多跳符号/数值推导、量纲/正负号守恒、全局定量自洽） | `multihop_derivation_sft_invariant_checklist_and_zpd_rlvr` | **`58.5%`**（跨赛道核心主战场；`View 3` 头号高 ROI 焦点为 `C4 × 生化` 与 `C4 × 物理材料`） |
| **`C5_executable_implementation`** | **可执行实现与鲁棒性**（零 Bug 代码落地、库函数调用、数值稳定性与数组广播边界） | `sandbox_verified_api_and_broadcast_robust_code_sft_rlvr` | 代码专项达 **`40.0%`**（常与 `C3` 算法建模共现 `C3 × C5`） |
| **`C6_compliance_and_calibration`** | **协议遵循与预算校准**（严格函数签名/`\boxed{}`/JSON 契约、Token 预算收敛防死循环、克制拒答） | `strict_schema_signature_contract_rlvr_and_stop_dpo_calibration` | `16.0%`（65K 代码基准高达 **`65.0%`**，直接驱动 `Stop-DPO`！） |

- **正交 Axis 2（静态 `5 大学科 × 4 大模态`）与 Axis 3（`M1..M4` 失效机制分诊）**：
  - `M1_single_axis_deficit`（`31.1%` 单点能力短板 → 单技能靶向补充）、`M2_multi_capability_coordination`（`20.3%` 多能力协同断裂 → 复合多跳链合成）、`M3_reasoning_drift_overthinking`（`18.9%` 反刍死循环截断或 `>25K` 啰嗦膨胀 → 最短轨迹压缩 + **`Stop-DPO`**）、**`M4_benchmark_defect`（`4.5%` 脏金标/坏单测/师生双败 → `--extract-defect-queue` 物理隔离，严禁喂入合成流水线！）** 及 `M0_mastered_clean`（`25.1%` 已掌握锚点 → D² 限额 `<=10%`）。
- **零额外 GPU 算力的 `Stop-DPO` 自动配对（`scaffold_hygiene_and_stop_dpo.py build-stop-dpo`）**：专门针对 **`M3 / C6` 反刍死循环**——在 `Pass@k` 摸底或 `Arm A v2` 抢救过程中，同一道题（同一个 `uuid`）常常天然同时产出“干净利落一次做对的短轨迹”与“反复自我怀疑撞穿长度上限（`finish_reason=="length"`）或啰嗦膨胀 `>= 2.0×` 仍做错的废片”。`build-stop-dpo` 直接把同题废片变废为宝，自动组装成 **`(Chosen: 同题最短零泄密过关轨迹, Rejected: 同题超长截断/反刍失败轨迹)`** 标准 OpenAI/ms-swift DPO 偏好对，无需多烧一秒钟 GPU 即可精准教会模型“算对且验完守恒律就果断落笔收尾”！

---

## 三、整套闭环跑通后，能带来哪些可预期的模型效果？

将上述三件套串联投产（配合本仓库 `rsi/` 四环门禁选点评测），可以在不盲目堆砌千万级低质语料的前提下，获得四项高度可复现的模型收益：

### 1. 击穿 RLVR“零梯度死区”，让 SFT 与强化学习真正形成正循环
- **传统痛点**：直接拿基座/初版模型跑 GRPO/RLVR 时，真正想提分的硬核盲区题全是 `0/8` 全错（组内奖励全 0，梯度为 0），已掌握题全是 `8/8` 全对（梯度也为 0），80% 的强化算力在空转。
- **闭环收益**：`0/4` 死区题经 **盲解清毒 + Arm A v2 中性规格抢救** 转化为零泄密 SFT 种子，先帮模型建立正确的领域概念框架；同时 `1–3/4` 黄金边界题按 `uuid` 严格零重叠留出一半给 RLVR，使 RLVR 题池几乎题题具备高奖励方差，每一步强化更新都打在刀刃上。

### 2. 一举两得：同时治好“多模态看图偷懒（~12.4K 欠思考）”与“纯文本死钻牛角尖（64K+ 超长截断）”
这是当前推理模型最典型的“冰火两重天”病症，闭环对症下药同时双向收敛：
- **多模态侧（治偷懒早停）**：未治理前，推理模型遇到带图科研/医学题时往往跳过读图细节直接猜答案，平均思考长度仅 **`12.4K` token**（0 截断，图表细分集甚至低至 `2.1K–5.3K` token，远低于同难度纯文本的 `37.8K` token），导致多模态准确率比纯文本暴跌 **`-21.5%`**。通过**去图盲测筛掉假多模态题 + 强制 `<think>` 三段式视觉证据盘点（`1. Visual Evidence Inventory -> 2. Domain Derivation -> 3. Sanity Check`，实测将多模态有效思考拉升 `+45.1%`）+ 选择题剥选项升维**，模型学会先扎实读图再落笔推理，跨模态断崖显著弥合。
- **纯文本/代码高难侧（治病态自我怀疑死循环与超长截断）**：在 360 道 65K 官方口径代码基准上，未精调的学生模型有 **`45.3%` 直接撞穿 65,536 token 上限被截断判负**（中位输出高达 **`61,187` token**）；在 20 题逐行取证深查中更发现，**`5` 道撞穿 65K 上限的失败题里，竟有 `3` 道早在 `<think>` 前中期（最早仅 `13%` 进度处）就已经写出了 100% 能过全部官方 `assert` 的完美代码**，却因缺乏果断收尾能力而陷入 700～1,700 次 `"Potential issue:"` 病态自我怀疑反刍直到耗尽预算！引入高信息密度闭卷教师蒸馏、Arm A v2 **“同过门控取最短无瑕轨迹”** 以及 **`scaffold_hygiene_and_stop_dpo.py build-stop-dpo` 同题零成本 `Stop-DPO` 偏好配对** 后，同题正确解答的中位长度仅需 **`6.7K–12.8K` token**——在正确率大幅跃升的同时实现 **`3–5×` 思维链压缩（实测 `4.77×–5.8×`）**，推理吞吐倍增且自我怀疑截断失分骤降。

### 3. 极高的样本效率与稀缺长尾专业域覆盖（~10× 扩增）
- 告别“扫 2.2 万道野生题只筛出 1,300 道（`5.9%`）且不敢信参考答案”的低效淘金：双路 XML 造题 + 2 轮自修将带可执行单测的净入库产率稳定在 **`~49.5%`**，且单题自带中位 19 条确定性 `assert`。
- 对 `scipy`、`sympy`、`networkx`、`rdkit`、`Bio`、`astropy`、`skimage` 等长尾科学计算库与小众硬核学科，可按需定向均衡合成，实测单轮即可将稀缺专业库有效训练覆盖度提升 **`~10×`**。

### 4. 稳基座、零虚高：抗“翘翘板效应”与可审计的真涨点
- **防遗忘抗退化**：通过 **`5:1` 监督 Token 保基座配比**（严剔 `Pass@4` 脆弱回放样本）与 **`<= 10%` D² 多样性简单锚点（`TV < 0.043`）**，防止专项刷题后出现通用能力掉点或简单题过度思考的“钟摆退化”。
- **真分数不自欺**：从 Stage 0 起通过 `decontaminate_v2.py` 与物理冻结的零重叠 **`Proxy-Dev`** 锁死评测隔离，所有交付包在单一扁平目录内自带 **`uuid` 1:1 对齐的 `verifiers.jsonl` + 独立可复跑 `verifier.py`**，任何涨点均可离线确定性复核。

---

## 四、5 分钟命令速查：如何把三件套串起来跑？

所有脚本均为 **Python 3.10+ 标准库零依赖实现**（`sympy` 与 HuggingFace `transformers` 为可选增强），在仓库根目录即可离线运行自检或接入你的数据目录：

```bash
# 1) 阶段 0：零矩阵误报 + 多模态感知的基准去污防火墙
python3 skills/posttrain-closed-loop/scripts/decontaminate_v2.py \
  --candidate ./runtime/raw_candidates.jsonl \
  --bench-dir ./runtime/eval_stems \
  --clean-out ./runtime/stage0_clean.jsonl \
  --report ./runtime/stage0_decontam_report.json --fail-on-hit

# 1.5) 阶段 0.5（可选）：带思考上下文的零生成 PPL 二维分桶异常选样排雷（只选样复核，绝不一刀切删短答案）
python3 skills/posttrain-closed-loop/scripts/ppl_anomaly_prescreen.py --help

# 2) 阶段 1：十类题型/符号 CAS/原子 Rubric 确定性校验器自检 + <1% 换金标负对照门禁
python3 skills/posttrain-closed-loop/scripts/typed_verifier.py --selftest --neg-control

# 2.5) 阶段 2.5：2026 H2 三轴多标签跨基准能力归因（顺序零漂移校验 + M4 缺陷自动隔离 + 三视图报告）
python3 skills/posttrain-closed-loop/scripts/universal_taxonomy_mapper.py --selftest
python3 skills/posttrain-closed-loop/scripts/universal_taxonomy_mapper.py \
  --spec "HLE-Sweep:hle:./runtime/passk_item_agg.jsonl" \
  --spec "Code-Eval:code:./runtime/graded_details.jsonl+./runtime/rollouts.jsonl" \
  --check-order-stability --extract-defect-queue ./runtime/m4_defect_quarantine.jsonl \
  --out-json ./runtime/taxonomy_3view.json --out-md ./runtime/taxonomy_3view.md

# 3) 代码专项扩量（可选并联）：自带可执行 assert 造题/沙盒 Stub 门禁/闭卷判分 + 5:1 同目录打包
python3 skills/exec-assert-code-synth/scripts/synth_and_repair_exec_assert.py --help
python3 skills/exec-assert-code-synth/scripts/mix_5to1_and_package_delivery.py --help
python3 skills/exec-assert-code-synth/scripts/verifier_template.py --help

# 4) 存量代码精炼与双错硬骨头 Arm A v2 六门控无泄密抢救（可选并联）
python3 skills/code-corpus-sft-refinery/scripts/rescue_step0_and_diff.py --help
python3 skills/code-corpus-sft-refinery/scripts/rescue_step2_neutral_specs.py --help
python3 skills/code-corpus-sft-refinery/scripts/rescue_step4_six_gates.py --help

# 5) 阶段 3 & 4：Pass@k + k=16 二项检验能力带分流（0 重叠 SFT/RLVR 切分）+ D² 核心集抽样与回放校验
python3 skills/posttrain-closed-loop/scripts/partition_and_d2_curate.py partition \
  --input ./runtime/passk_rollouts.jsonl \
  --exclude-prompts ./runtime/proxy_dev.jsonl \
  --out-dir ./runtime/routed
python3 skills/posttrain-closed-loop/scripts/partition_and_d2_curate.py d2-sample \
  --input ./runtime/routed/sft_routed.jsonl \
  --out-dir ./runtime/d2_coreset \
  --sample-ratio 0.20 --stratify-by domain --max-tv 0.043

# 5.5) 阶段 3 抢救与强化配套：四层去脚手架零痕迹门禁审计 + 同题零成本 Stop-DPO 配对构建
python3 skills/posttrain-closed-loop/scripts/scaffold_hygiene_and_stop_dpo.py --selftest
python3 skills/posttrain-closed-loop/scripts/scaffold_hygiene_and_stop_dpo.py audit-rescued \
  --input ./runtime/routed/rescued_candidates.jsonl \
  --clean-out ./runtime/routed/rescued_clean_sft.jsonl \
  --report ./runtime/routed/scaffold_hygiene_report.json
python3 skills/posttrain-closed-loop/scripts/scaffold_hygiene_and_stop_dpo.py build-stop-dpo \
  --input ./runtime/passk_rollouts.jsonl \
  --output ./runtime/routed/stop_dpo_pairs.jsonl \
  --report ./runtime/routed/stop_dpo_report.json

# 6) 阶段 5：安全版 Thinking-SFT 归一化与训前零重叠/非空 <think>/PPL 保护终检
python3 skills/posttrain-closed-loop/scripts/swift_prep_and_audit.py prep \
  --input ./runtime/d2_coreset/selected_coreset.jsonl \
  --output ./runtime/delivery/train.ready.jsonl \
  --reasoning-effort xhigh --max-thinking-tokens 65536 \
  --overlong-policy error --report ./runtime/delivery/preflight_audit.json

# 7) 阶段 5.5（周会/验收汇报）：一键生成 16:9 横屏宽幅（1420px / SVG 1240）单列 5 图纯图表 HTML 汇报页
python3 skills/posttrain-closed-loop/scripts/render_widescreen_report.py --selftest
python3 skills/posttrain-closed-loop/scripts/render_widescreen_report.py \
  --write-template ./runtime/report_metrics.json \
  --out-html ./runtime/report_site/index.html
```

---

## 五、从 5,479 验收包扩至 10,000+ 的四源防同质化策略与 16:9 纯图表汇报法

### 1. 什么才算“真正验收过关的好数据”？（黄金区分度标尺）
在 `5,479` 条科学代码包的独立验收中，实测确立了极具指导意义的黄金标尺：
- **基线模型（`Qwen3.8-Next`）`Pass@1`：`34.5%`**
- **双教师标杆（`Kimi-3.1` / `DeepSeek`）`Pass@1`：`85.0%` / `87.0%`**
- **净可教提分空间：`+50.5 pt ~ +52.5 pt`**（配合 `500` 次扰动错解负控 `0` 误放）

为什么基线不是 `0%` 而是 `~1/3`？如果训练集 100% 全塞学生完全不会的极难题，会破坏模型对常规任务的长度先验与底盘稳定性；保留 **~20% `Pass@4 = 4/4` 紧凑（`<= 14.5K`）真会题稳底盘 + 55% 过思考压缩/高方差边界题 + 25% 硬盲区突破题**，既守住原生能力不退化，又留出 50+ 个百分点的确定性涨分空间。

### 2. 扩充到 10,000+ 时如何防止“自造题越造越像”？
- **四源异构供题**：拒绝在几百道内部种子上无限套娃改写，组合 ① 外源公开高难理科种子代码化、② 17 个真实科学计算库 API 专题新造（单专题硬上限 `<= 35` 题）、③ 存量长尾无单测好题补写确定性 `assert` 升维、④ `~20%` `4/4` 紧凑会做题稳底盘。
- **`[MULTI_ASSERT_DIAG]` 全断言聚合诊断**：沙盒改写顶层 `assert` 一次性汇总全部失败断言，避免两轮自修“打地鼠”，实测将两轮修复可用率从 `57.2%` 提升至 **`66.8%–69.9%`**。
- **双重防雷同门禁**：合包强制执行 **题干 Embedding 余弦相似度 `<= 0.85`** 与 **变量归一化 AST 结构 Jaccard `<= 0.80`**。

### 3. 16:9 横屏投影全图表汇报法（`render_widescreen_report.py`）
技术评审与周会投影（`1920×1080`）最忌多列小卡片墙、顶部干巴巴的数字框与大段解释文字。我们固化为 **`1420px` 宽幅单列 + 原生 `SVG viewBox 1240` 五图叙事流**（汇报人现场口播，图表一滚到底）：
1. **图 01 核心结论**：直接亮独立验收对比柱图（`34.5% → 85% / 87%`）与同题思考减重对比；
2. **图 02 多榜摸底 vs 造数主战场四级差距放大阶梯**：左看外部榜单摸底差距，右看主战场如何从「① 原池底数（75% 已会）→ ② `360` 题抽样外推原池差距（+39.7pt）→ ③ `20` 题自造新题验证老师 100% 满分且拉开差距 → ④ `5,479` 终版混配包把差距放大锁定至 +52.5pt」；
3. **图 03 Validation 沙盒粗筛瀑布图** → **图 04 答对/答错四路分层树** → **图 05 细错因归纳通用 `C1..C6` 六大原子能力分桶热力图**（省去汇报页上的顺序漂移等方法学支线，把质检详表与真题原话收进折叠抽屉）。

更多工程细节与实测参数请参阅：
- 2026 H2 三轴多标签跨基准能力坐标与焦点问题选取规范（`C1..C6 × Subject/Modality × M1..M4`）：[skills/posttrain-closed-loop/references/universal-7bucket-taxonomy-2026h2.md](../skills/posttrain-closed-loop/references/universal-7bucket-taxonomy-2026h2.md)
- 跨领域 5 大实证陷阱、断网零自偏见降级协议与 4 个领域适配器规范：[skills/posttrain-closed-loop/references/empirical-pitfalls-and-adapters.md](../skills/posttrain-closed-loop/references/empirical-pitfalls-and-adapters.md)
- 代码双错硬骨头 Arm A v2 vs Arm B 同题实证记分卡：[skills/code-corpus-sft-refinery/references/hint-rescue-arm-a-v2.md](../skills/code-corpus-sft-refinery/references/hint-rescue-arm-a-v2.md)
- 可执行 `assert` 四批次放量与 65K 四象限实测手册：[skills/exec-assert-code-synth/references/benchmarks-and-pitfalls.md](../skills/exec-assert-code-synth/references/benchmarks-and-pitfalls.md)
- 全仓四层架构与单写者安全门禁总览：[docs/ARCHITECTURE.md](ARCHITECTURE.md)
