<div align="center">

# Paper-Agent 3.0

**“这篇论文的结论，哪组实验能支撑？”**

上传 PDF，用中文提问，沿着引用核对原文。<br>
你的研究兴趣和讲解偏好，下次对话也记得。

[快速开始 ↓](#快速开始)　·　[它能做什么](#它能做什么)　·　[一次提问如何被回答](#一次提问如何被回答)　·　[交互式介绍页 ↗](https://zhenghao9103.github.io/Paper-Agent/)

![Python](https://img.shields.io/badge/Python-3.11-7aa7ff?style=flat-square)
![Windows](https://img.shields.io/badge/Windows-64--bit-7aa7ff?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-f2bd63?style=flat-square)
![Local first](https://img.shields.io/badge/parse%20%2B%20retrieval-local-5fe3d0?style=flat-square)

</div>

![Paper-Agent 3.0 架构图：论文知识库、研究问答与跨会话记忆](frontend/public/readme/paper-agent-3-architecture.png)

## 为什么是它

- **先取证，再作答。** 问题先被拆成需要核对的要点，围绕证据缺口继续检索；证据不足时停止给出结论，而不是补一个看起来合理的答案。
- **引用可核对。** 回答只能引用已被使用的证据，每条引用绑定论文、页码与片段，可以回到知识库看原文。
- **本地优先。** 论文解析、向量索引与检索都在本机完成；回答模型与可选的云端路由使用你自己配置的服务。
- **跨会话记忆。** 研究兴趣、偏好与讲解方式会被记住；记忆只用于调整上下文和讲解方式，不充当论文证据。

## 它能做什么

| 模块 | 能力 |
| --- | --- |
| 论文知识库 | 批量上传 PDF，由 MinerU 解析正文、公式、表格与图片；结构化元素与检索片段分开保存，可查看解析内容、重新解析 |
| 混合检索 | BM25 匹配术语，BGE-M3 向量召回语义片段，RRF 融合后由 BGE-Reranker 重排 |
| 研究问答 | Router 按问题复杂度选择 `direct` / `simple_rag` / `agentic_rag`；Agentic RAG 最多拆 8 条可验证要点，默认最多 3 轮、5 次工具调用、180 秒 |
| 引用与核验 | 引用必须是已用证据的子集；生成后逐条检查要点支持情况，未通过则按修复指令重写 |
| 跨会话记忆 V3 | 情景、语义与程序记忆（Skill）；语义记忆覆盖偏好、研究兴趣、研究上下文与待办，每条记忆可追溯来源交互 |
| 论文分析与 arXiv | 一键生成中文论文笔记；按关键词检索 arXiv，补充本地知识库之外的背景 |
| 可选 Compute | 在隔离的 Docker 沙箱中执行 Python，返回真实结果与可下载产物（默认关闭） |

## 一次提问如何被回答

```mermaid
flowchart LR
  Q["问题 + 会话上下文"] --> R{"Router<br/>三分类"}
  R -->|direct| D["文档记录 / 直接作答"]
  R -->|simple_rag| S["规划查询<br/>一轮混合检索 + 重排"]
  R -->|agentic_rag| A["拆解要点<br/>多轮检索 + 证据裁决"]
  S --> E["证据包"]
  A --> E
  E --> G["生成回答"]
  G --> V{"引用核验"}
  V -->|通过| O["带引用的回答"]
  V -->|未通过| G
```

| 路径 | 什么时候走 | 实际行为 | 例子 |
| --- | --- | --- | --- |
| `direct` | 不需要论文证据 | 查本地文档记录；普通概念问答由回答模型生成 | “我上传了几篇论文？” |
| `simple_rag` | 一轮固定检索即可回答 | 规划查询 → 混合检索与重排 → 依据证据作答 | “这篇论文的消融实验用了哪些指标？” |
| `agentic_rag` | 需要拆解、跨论文比较或处理证据冲突 | 拆成要点 → 围绕缺口继续检索 → 证据裁决 → 生成并校验 | “比较两篇论文的实验设置，哪些差异会影响结论？” |

研究循环中的工具限定在白名单内（混合检索、片段邻域、文档检视），参数先在本地校验；检索通道降级、证据不足、答案核验未通过都会记录在执行轨迹中。回答以流式方式返回，并实时显示当前处理阶段。

<details>
<summary><strong>记忆 V3 的三种记忆与运行模式</strong></summary>

| 记忆 | 作用 | 例子 |
| --- | --- | --- |
| 情景记忆 | 按需关联支撑记忆写入的消息、反馈或会话检查点 | 保留用户在哪次讲解后要求改变解释顺序 |
| 语义记忆 | 跨会话复用偏好、研究兴趣、研究上下文与待办 | “记住，我主要研究多视图聚类” |
| 程序记忆 | 从明确反馈或有可核验结果的交互中提炼带适用条件与步骤的 Skill | 下次解释数学概念时，先给数字例子再给定义 |

普通问答默认通过 **RSI** 先选最多 3 个相关簇，再从中取最多 4 条有效策略。在 `backend/.env` 中设置 `PROCEDURAL_MEMORY_MODE`（`rsi` / `flat` / `write` / `off`），重启后生效，默认 `rsi`。

</details>

## 快速开始

准备 **64 位 Windows、Python 3.11 和 Git**，完整安装需要至少 20 GB 可用空间并联网下载解析与检索模型。在 PowerShell 中选择一种安装方式。

<details open>
<summary><strong>本地路由</strong>　·　默认方式，需要 Git LFS</summary>

首次安装会下载约 1.1 GB 的路由模型。

```powershell
git lfs install
git clone https://github.com/Zhenghao9103/Paper-Agent.git
cd Paper-Agent
.\setup.ps1
```

</details>

<details>
<summary><strong>Jev 云端路由</strong>　·　使用 Jev API 密钥</summary>

此方式跳过本地路由模型下载。论文解析和检索仍在本地运行。

```powershell
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone https://github.com/Zhenghao9103/Paper-Agent.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
cd Paper-Agent
.\setup.ps1 -RouterProvider jev
```

安装后，在项目根目录的 `.env` 中填写 `JEV_API_KEY`。

</details>

### 配置回答模型

编辑项目根目录的 `.env`，填入你的 OpenAI 兼容模型服务信息。两种安装方式都需要这一步。

```dotenv
AGENT_BASE_URL=https://your-provider.example/v1
AGENT_API_KEY=your_api_key
AGENT_MODEL=your_model
```

### 打开聊天页

```powershell
.\.venv\Scripts\python.exe main.py
```

浏览器会自动打开[本地聊天页](http://127.0.0.1:8000)。上传第一篇论文，等状态变为 `indexed`，就可以开始提问。

## 适用场景

- **精读单篇论文**：追问实验设置、消融指标与公式含义，每个结论都能回到具体页码。
- **跨论文比较**：把比较维度拆成要点，逐篇取证后再综合，冲突的结论会被保留而不是被抹平。
- **文献调研**：用 arXiv 检索补充本地知识库之外的研究背景与选题线索。
- **长期研究方向**：研究兴趣与讲解偏好跨会话保留；需要算数据或出图时用隔离沙箱执行并下载产物。

## 可选的 Sandbox Compute

标准安装即可使用 Research。需要执行计算时，先准备 Docker Desktop 的 Linux 容器引擎，在项目根目录运行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-sandbox.txt
.\.venv\Scripts\python.exe -m venv .tools/sandbox-venv
.\.tools\sandbox-venv\Scripts\python.exe -m pip install './sandbox_runtime[mcp]'
docker build -t paper-agent-sandbox:0.1.0 sandbox_runtime/images/python
$env:SANDBOX_ENABLED = 'true'
$env:SANDBOX_PYTHON_EXECUTABLE = (Resolve-Path '.tools/sandbox-venv/Scripts/python.exe').Path
```

从同一 PowerShell 启动或重启 Paper-Agent，在聊天页选择 **Compute**。计算在临时 Linux 容器内执行（非 root、禁网络、只读根文件系统、资源上限），未启用时不会在宿主机执行生成代码。执行环境与产物说明见 [Sandbox Runtime](sandbox_runtime/README.md)。

## 使用前请知道

- 安装脚本目前面向 **64 位 Windows + Python 3.11**。
- 需要自备 **OpenAI 兼容的回答模型服务**；Router 只负责选择问答路径。
- Router 可用本地 Qwen3-1.7B（需 Git LFS，约 1.1 GB）或 Jev 云端路由。
- **Compute 默认关闭**，启用需要 Docker。
- 各项模型与工具的版本与校验值见[资源锁定清单](resources.lock.json)。

<details>
<summary><strong>仓库结构与更多图示</strong></summary>

```text
backend/          FastAPI 服务：解析、检索、研究循环、记忆、评测接口
frontend/         知识库页面（Vite + React）与聊天运行时
eval/             RAG、Router 与记忆评测
openspec/         能力规格：程序记忆、情景记忆、沙箱计算
sandbox_runtime/  可选的隔离计算运行时
scripts/          安装与自检脚本
tests/            程序记忆测试
```

- [Agentic RAG 从问题拆解到证据校验的流程](frontend/public/readme/agentic-rag-workflow.png)
- [Memory V2 架构图](frontend/public/readme/memory-v2-architecture.png)
- [后端配置示例](backend/.env.example)：路由、模型、检索、记忆与 Sandbox 的全部配置项

</details>

## 开发与评测

- [程序记忆测试](tests/procedural_memory)覆盖跨会话使用、来源追溯、索引恢复和数据库升级。
- [Memory V3 开发评测](eval/memory/RESULTS.md)记录四组对照的逐项结果与局限。
- [Router 评测](eval/router/README.md)与 [RAG 评测](eval/rag/)提供路由分类、检索和回答质量的复现入口。
- 从 2.2 升级时先备份 SQLite 与 Chroma，再运行 `.\.venv\Scripts\python.exe -m alembic -c backend/alembic.ini upgrade head`。

[MIT 许可证](LICENSE)
