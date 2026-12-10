# 实战血泪避坑清单与硬门控（实测沉淀，跨领域通用）

以下 10 条均来自真实端到端压测（`student-thinking-model` × `Cross-Family Judge` × `DeepSeek` 跨家族裁判，2026-12-07），新领域复用 `sft-gap-distill-loop` 时**严禁跳过**：

1. **物理切池必须先于一切分析（75/25 + `chmod -R a-w`）**
   - 切池后立刻对 `local_holdout_25/` 加只读锁，且所有 `diagnose` / `audit` 脚本在运行前硬断言与 `local_holdout_25/` 零 ID 交集；否则一旦把测试题当驱动池看错例，本地无偏尺子就彻底报废。
2. **严禁把 75% 驱动池原题或“换数浅改写”塞进 SFT**
   - 6B 激活级小参数 MoE 极易过拟合表面模板，在对抗方盲测卷上不涨反掉。`audit` 阶段必须把 **75% 驱动池 + 25% 锁死盲测池** 双向写进 13-gram / TF-IDF / dHash 去污索引，强迫 80%+ 合成样本来自全新外部语料或程序化载体。
3. **优先选用清洗修订版诊断基准（避开脏题假弱点）**
   - 原版 SciCode 65 题中 58 题存在规格矛盾或错误冻结 target，直接导致 `student-thinking-model` 主问题 0/30；切到 2026 修订版 `SciCode-Verified v2.2`（校验 `test_data_cleaned.h5` MD5）后真实主问题率立刻浮现为 `18.8% (no_bg)` / `33.3% (with_bg)`，子步 `56.2%–62.5%`。
4. **先分清「长度截断死循环」vs「真实能力硬伤」**
   - 实测 `student-thinking-model` 在 GPQA-Diamond 32K 基线下 `B01` 中 **89% 为 32K 截断**（放宽到 81K 后它自己用 45K–62K tokens 做对了 10/13！）；HLE `B01` **86% 为截断**；`SciCode-Verified` 失败主问题 **56%–66% 为 `TRUNCATED_NO_CODE`**。
   - **对策**：当 `B01_truncation_ratio >= 0.45` 时，蒸馏阶段必须切为 `shortest_clean`（选干净无循环的最短正确老师链，把 32K+ 压回 4K–10K），而不是盲目堆超长思维链。
5. **警惕基线日志里混入“放宽预算重跑”的重复行**
   - 同事或脚本若把截断题以更高 `max_tokens`（如 81,920）追加到同一 JSONL，`diagnose` 用 last-write 会把 32K 基线虚高 `+5.4%`。`gap_loop_cli.py diagnose` 默认 `--student-keep first`，严格守住单次定额口径。
6. **老师模型第三人称品牌自称泄漏（极易逃过常规正则）**
   - 实测 `cross-family-judge` 在 `pilot-v1` 中有 **13.1%（18/137）** 的思考链在 `reasoning_content` 里用第三人称自称 `"Kimi needs to solve..."` / `"Kimi will compute..."`，完全绕过只匹配完整模型全称（如 `kimi-k2.5`）的过滤词。`gap_loop_cli.py` 已内置完整词边界正则 `\bkimi\b` / `\bmoonshot\b` / `\bclaude\b` / `\bdeepseek\b` / `\bopenai\b` 硬拦截，**且必须剔除 base64 图片字段后仅扫文本**，防止误杀随机 base64 串。
7. **思考型跨家族裁判必须给足 `max_tokens >= 2048`**
   - 用 `strong-teacher-model` 等带思考链的模型做短答语义等价裁判或数据抽检时，`max_tokens=256/512` 会导致模型思考还没结束就截断、返回空 `content`（实测触发 72% `unparsed`）。统一设为 **`max_tokens=2048`** 后解析率恢复稳定。
8. **慢超时重连风暴防护（避免 1 条挂起拖死 24 并发池 50 分钟）**
   - 远端网关偶发单条 TCP 假死；若 `--timeout 600` × `max_retries=5`，单条就能卡死整个阶段 50 分钟！`llm_gateway.py` 已硬编码区分：**HTTP 429 走 5 次指数退避（5s→30s），但 socket/read timeout 最多重试 1 次（总计 2 次）**，且常规 MCQ/多模态 `--timeout` 设为 `240s`。
9. **真实目标学生模型 Jinja 模板与 Tokenizer 零损耗核验**
   - 如 `student-thinking-model` 的 `chat_template.jinja` 仅接受 `reasoning_effort ∈ {'xhigh', 'medium', 'low'}`，传 `'high'` 直接 HTTP 400 / Jinja 报错。上线前必须用目标模型本地真实 `AutoTokenizer` 对 100% 导出样本跑 `apply_chat_template` 并审计截断率与 `<think>` 边界。
10. **算力与网关调用礼仪**
    - 本地/局域网推理与直连路由一律 `ProxyHandler({})` 绕过本地代理；大批量学生筛选优先独立启卡（如单独部署 `8×H100` vLLM 实例，16 并发零报错稳定筛选），不用时立刻停卡释放并做好环境隔离防止误调。
11. **摸底前必读模型目录 `generation_config.json` + `README.md`（绝不拍脑袋硬编码 `temp=0.6 / 16K–32K`！）**
    - 血泪实测：`student-thinking-model` 本地权重目录的 `generation_config.json` 与 `README.md`（Best Practices）明确写明 Thinking Mode 官方参数为 **`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`** 且需充足输出长度（`81,920` tokens）。
    - 错误沿用惯例 `temp=0.6 + 16K/32K` 会把 GPQA-Diamond 从官方 **`91.4%`** 人为压低成 `80.8%`（制造 33 个假性截断）、MMMU-Pro 10-opt 从 **`79.0%`（0 截断）** 压低成 `72.3%`（25 截断），导致诊断严重失真、把造数预算打歪到本来已经 91% 的强项上。
    - **硬门控**：每次接入新学生模型，Stage 2 开跑前**必须先核对 `generation_config.json`、`README.md` 的 Sampling/Output Length 章节与 `chat_template.jinja`**，并按官方解码口径跑主基线（如需压测低预算截断，仅作为辅助副口径，不得替代官方口径定短板）。
12. **三窗口解耦铁律与「20 题探针定窗口法」（彻底告别拍脑袋猜 `max_tokens`）**
    - 永远把**评测上限**、**老师生成上限**、**SFT 入库长度门控**彻底解耦，并严守不等式：**`SFT 完整过滤上限 (≤32K) < 训练 packing_length (64K–128K) ≤ 推理/评测 max_tokens (65K–81K+)`**：
      - **① 评测/摸底上限**：`max_tokens` 只是天花板不是固定消费（短题到 EOS 就停，不多花钱）。强推理模型硬题一律直接开 **`65,536–81,920`**（以 20 题最难样本探针实测 **`finish_reason=='length'` < 2%** 为硬标准）。
      - **② 老师蒸馏生成上限**：同样放宽到 **`65,536–81,920`** 让老师完整解出硬题，靠 **`N=4~8` 拒绝采样 + 长度正则化 / JET（Just-Enough Thinking）择优挑简洁链** 控长，严禁靠砍生成上限硬截断。
      - **③ SFT 训练样本长度门控**：宁可整条过滤重采，严禁中途硬截断 `</think>` 或尾部答案；结合目标 Megatron-SWIFT 实际 `packing_length=65K–128K`，单轮无工具硬题可安全放到 **`<= 32,768`**（0% 硬截断）。
