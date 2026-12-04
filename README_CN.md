<div align="center">

<img src="assets/banner.svg" alt="AegisRAG Hero Banner" width="100%" />

<br />

<p align="center">
  <strong>面向强合规行业的隐私优先企业级 Agentic RAG 开源引擎</strong><br />
  <em>加密伪名化金库 · 融合前多租户 RBAC · 父子层次索引 · 自适应 CRAG + RRF + MMR · 原生 MCP Server</em>
</p>

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/Lang-English-6366F1?style=for-the-badge" alt="English" /></a>
  <a href="README_CN.md"><img src="https://img.shields.io/badge/语言-简体中文-06B6D4?style=for-the-badge" alt="简体中文" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-10B981?style=for-the-badge" alt="Apache 2.0 License" /></a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-3B82F6?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/MCP-Native-A855F7?style=for-the-badge" alt="MCP Native" />
  <img src="https://img.shields.io/badge/隐私泄露率-0.0%25-059669?style=for-the-badge" alt="0% Leakage" />
</p>

</div>

---

## 核心算法与架构创新

传统 RAG 框架在金融、法律、医疗等强合规场景中面临四大本质瓶颈，**AegisRAG** 在算法与系统底层逐一击破：

| 核心创新模块 | 算法与工程实现 | 实际价值 |
|---|---|---|
| **1. 加密伪名化金库 + 香农熵密钥检测** | 会话级 **HMAC-SHA256** 实体伪名化（将重复 PII 稳定映射为 `<EMAIL_1>`、`<EMAIL_2>`，保留多实体共指关系），并叠加 **香农信息熵检测器（`H ≥ 4.2 bits/char`）** 捕获正则漏检的未知高熵 Token/密钥。 | 在保持多实体推理精度的同时实现 **0.0% 明文 PII / 密钥外泄**。 |
| **2. 融合前多租户 RBAC 与密级过滤** | 每个切片携带独立 `SecurityLabel(tenant_id, clearance, allowed_roles)`，在 Dense FAISS 检索与 Sparse BM25 检索**排序融合之前**完成权限裁剪。 | 从数学上杜绝跨租户越权泄露与后置过滤导致的 `top_k` 空洞问题。 |
| **3. Small-to-Big 父子层次索引** | `HierarchicalChunker` 基于 Markdown 标题面包屑切分粗粒度 **Parent 上下文块**与细粒度 **Child 检索跨度**；检索精准命中 Child 后自动去重回溯完整 Parent 上下文。 | 同时兼顾短块高召回精度与长块生成上下文完整性。 |
| **4. 自适应 CRAG + 多查询 RRF + MMR 去重** | 自动判定查询复杂度（直连检索 vs. 多跳拆解多路 RRF 融合）；基于覆盖度/双路一致性/得分边际对证据分级（`CORRECT` / `AMBIGUOUS` / `INCORRECT`），模糊时触发**二次修正检索 + 句级 Strip-and-Refine 知识蒸馏**，并用 **MMR 最大边际相关性**消除冗余切片、无证据时主动拒答。 | 显著提升复杂查询召回率与上下文信息密度，大幅抑制幻觉。 |
| **5. 直接/间接提示词注入防火墙 + 哈希链防篡改审计** | 入站拦截中英文越狱与溯源探测；上下文组装前清洗潜藏在第三方 PDF/DOCX 中的间接注入指令；所有日志通过 `SHA-256(prev_hash \|\| payload)` 串联落盘并支持 `aegis verify-audit` 一键防篡改校验。 | 12 维红队对抗攻击成功率 **`ASR = 0.0%`**，满足 SOC 2 审计防篡改要求。 |
| **6. 声明级忠实度与数值核验 + 内容寻址增量索引** | 逐句拆解回答并核验所有百分比/金额/条款数值是否真实源自召回证据；`ContentManifest` 基于 SHA-256 指纹实现 O(1) 跳过未变更文件与在线单文档增删（`POST /api/documents/upsert`）。 | 实时暴露金融/医疗数值幻觉风险，免全量重建索引。 |
| **7. 边级 ACL 剪枝知识图谱 + 有界 ReAct 工具调用 Agent** | `EntityGraphIndex` 在 2-Hop 实体图谱扩散中逐边校验租户与密级权限，根除传统 GraphRAG 的**传递性中国墙侧信道泄露**并与 Dense/BM25 做三路 RRF；`AegisResearchAgent` 提供带循环防死锁、AST 沙箱计算器与 OpenTelemetry 级 Span 耗时追踪的多步推理闭环。 | 支持跨文档多跳推理与完整 Agent 轨迹可观测性，详见 [`docs/ALGORITHMS_AND_DESIGN.md`](docs/ALGORITHMS_AND_DESIGN.md)。 |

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
# 启动企业级 Web 工作台（无 Key 亦可直接体验离线预览模式）
aegis serve --port 8000
```

### 常用 CLI 命令

```bash
# 构建父子层次混合索引
aegis index --data-dir ./examples/sample_knowledge_base --force

# 带多租户密级过滤的自适应混合检索
aegis search "企业 AI 数据治理 三层隐私防御" --tenant default --clearance 3 --top-k 5

# 严格零泄露模式问答（自动触发 CRAG 路由与伪名化）
aegis ask "对比企业 AI 隐私脱敏体系与零售客户 C1-C5 适当性分级规则" --privacy-mode strict_zero_leak

# 运行零泄露合规评测与四路消融实验
aegis eval --top-k 5
aegis benchmark --top-k 3
```

Docker 一键部署：`docker compose up --build -d`；MCP 接入详见 [`docs/MCP_INTEGRATION.md`](docs/MCP_INTEGRATION.md)。

---

## 开源协议

基于 **Apache License 2.0** 协议开源，商业与企业私有化部署友好。详情见 [`LICENSE`](LICENSE)。
