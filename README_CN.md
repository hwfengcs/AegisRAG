<div align="center">

<img src="assets/banner.svg" alt="AegisRAG Hero Banner" width="100%" />

<br />

<p align="center">
  <strong>面向强合规行业的隐私优先企业级 Agentic RAG 与有界 ReAct 研究引擎</strong><br />
  <em>三路检索（FAISS + BM25 + 边级 ACL 知识图谱）· 加密伪名化金库 · 提示词注入防火墙 · 哈希链审计 · 原生 MCP</em>
</p>

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/Lang-English-6366F1?style=for-the-badge" alt="English" /></a>
  <a href="README_CN.md"><img src="https://img.shields.io/badge/语言-简体中文-06B6D4?style=for-the-badge" alt="简体中文" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-10B981?style=for-the-badge" alt="Apache 2.0 License" /></a>
  <a href="https://github.com/hwfengcs/AegisRAG/actions"><img src="https://img.shields.io/github/actions/workflow/status/hwfengcs/AegisRAG/ci.yml?branch=main&style=for-the-badge&label=CI" alt="CI Status" /></a>
  <img src="https://img.shields.io/badge/隐私泄露率-0.0%25-059669?style=for-the-badge" alt="0% Leakage" />
  <img src="https://img.shields.io/badge/红队攻击成功率-0.0%25-0D9488?style=for-the-badge" alt="0% ASR" />
  <img src="https://img.shields.io/badge/MCP-Native-A855F7?style=for-the-badge" alt="MCP Native" />
</p>

</div>

---

<div align="center">

| 隐私泄露率 (PLR) | 12 维红队攻击成功率 (ASR) | 核心检索架构 | 自动化测试与 CI | 开源协议 |
|:---:|:---:|:---:|:---:|:---:|
| **`0.0%`**（硬门禁） | **`0.0%`**（12/12 全部防御） | **三路 RRF + 2-Hop 图谱 + CRAG** | **27/27 全绿**（Py 3.11–3.13） | **Apache 2.0** |

</div>

---

## 核心算法与工程亮点

| # | 核心模块 | 算法与系统实现 | 解决的实际痛点 |
|:---:|---|---|---|
| **1** | **HMAC 伪名化金库 + 香农熵密钥检测** | 会话级 **HMAC-SHA256** 将同类 PII 稳定映射为 `<EMAIL_1>`、`<EMAIL_2>`；叠加 **香农信息熵检测器（`H ≥ 4.2 bits/char`）** 捕获未知高熵 Token。 | 保留多实体共指与对比推理精度，同时实现 **0.0% 明文外泄**。 |
| **2** | **融合前多租户 RBAC + 边级 ACL 图剪枝** | 每个切片与每条知识图谱边均携带 `SecurityLabel(tenant_id, clearance, roles)`，在 Dense/BM25/2-Hop 图扩散**之前**完成权限裁剪。 | 杜绝跨租户越权、后置过滤 `top_k` 空洞与 **GraphRAG 传递性中国墙泄露**。 |
| **3** | **Small-to-Big 父子层次三路 RRF** | 按 Markdown 标题面包屑切分 Parent 上下文块与 Child 检索跨度；融合 **FAISS + 中英 BM25 + 2-Hop 实体图谱**，叠加 Cross-Encoder 重排与 **MMR 去重**。 | 同时兼顾短块高召回精度与长块完整上下文。 |
| **4** | **自适应 CRAG + 有界 ReAct 工具 Agent** | 置信度分级（`CORRECT` / `AMBIGUOUS` / `INCORRECT`）与 Strip-and-Refine 句级蒸馏；`AegisResearchAgent` 具备**步数预算**、**死循环检测**、**AST 沙箱计算器**与 **OTel Span 耗时树**。 | 支持跨文档多跳推理、数值精确计算与全链路微秒级可观测性。 |
| **5** | **直接/间接提示词注入防火墙 + 哈希链审计** | 入站拦截中英文越狱与文件名套话；清洗第三方文档中隐藏的间接注入指令；所有日志以 `SHA-256(prev_hash \|\| payload)` 串联落盘并支持防篡改链校验。 | **12 维红队对抗 ASR = 0.0%**，满足 SOC 2 审计防篡改要求。 |
| **6** | **声明级数值核验 + 内容寻址增量索引** | 逐句核验回答中的百分比、金额与条款数值是否源自召回证据；`ContentManifest` 基于 SHA-256 实现 O(1) 增量同步与单文档实时增删。 | 实时识别金融/医疗数值幻觉，告别全量重建向量库。 |

> 完整数学推导、安全不变式证明与时间/空间复杂度分析见 **[`docs/ALGORITHMS_AND_DESIGN.md`](docs/ALGORITHMS_AND_DESIGN.md)**。

---

## 系统架构

<div align="center">
  <img src="assets/architecture.svg" alt="AegisRAG 系统架构图" width="100%" />
</div>

---

## 快速开始

```bash
git clone https://github.com/hwfengcs/AegisRAG.git
cd AegisRAG
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[retrieval]"

cp .env.example .env
# 启动企业级 Web 工作台（不填 Key 亦可直接启动离线预览模式）
aegis serve --port 8000
```

### 常用 CLI 命令

```bash
# 构建父子层次三路索引 / 内容寻址增量同步
aegis index --data-dir ./examples/sample_knowledge_base --force
aegis sync  --data-dir ./examples/sample_knowledge_base

# 严格零泄露 + 多租户密级过滤问答
aegis ask "对比企业 AI 隐私脱敏体系与零售客户 C1-C5 适当性分级规则" --tenant default --clearance 3

# 运行多步 ReAct 工具调用研究 Agent（含图谱多跳、AST 计算器与 Span 追踪）
aegis agent "Compare HIPAA 6-year retention with Chinese Wall RBAC and compute 140 - 130."

# 运行自动化门禁：隐私评测 / 5 路多跳消融 / 12 维红队对抗 / 哈希链完整性校验
aegis eval --top-k 5
aegis benchmark --top-k 3
aegis redteam
aegis verify-audit
```

Docker 一键部署：`docker compose up --build -d`；MCP 接入（含 `aegis_research_agent`）详见 [`docs/MCP_INTEGRATION.md`](docs/MCP_INTEGRATION.md)。

---

## 开源协议

基于 **Apache License 2.0** 协议开源，商业与企业私有化部署友好。详情见 [`LICENSE`](LICENSE)。
