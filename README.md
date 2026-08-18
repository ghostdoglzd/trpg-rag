# TRPG RAG

把任意 TRPG 规则书（PDF）转换成可检索、可问答的 RAG 知识库，为 GM 主持 / 规则问答 / LLM 集成提供支持。

支持多规则书，通过「书签优先 + 自动探测」的检测器链解析各种排版的规则书。

## 功能特性

- **PDF 解析**：书签优先，缺失时自动探测（章节/小节/噪声/表格）
- **分块**：按规则条目分块，建立父子文档关系（父=章节，子=小节）
- **混合检索**：BM25 关键词 + FAISS 向量 + RRF 融合 + Reranker 精排
- **多规则书**：每本规则书独立向量库，可自由切换/联合
- **评测体系**：Recall@k / MRR，支持自定义测试集
- **多种接口**：Python API / CLI / HTTP REST / MCP Server / Web 前端

## 版权与许可

- **代码**：本项目的 RAG 引擎（`core/`、`service/`、`interfaces/`、`app/` 等）为独立创作，采用 **MIT** 许可，见 [LICENSE](LICENSE)。
- **示例规则书**：`data/` 下的规则书均为粉丝同人作品，采用 **CC BY-NC-SA 4.0** 许可，**禁止商业用途**：
  - 《明日方舟 TRPG 规则书 v0.36》（作者：Daniel 扭蛋），使用详见 [LICENSES/ARKNIGHTS.md](LICENSES/ARKNIGHTS.md)
  - 《行于泰拉-明日方舟TRPG核心规则书 v0.3》（主创：泰拉旅社编辑组），使用详见 [LICENSES/XINGYUTAILA.md](LICENSES/XINGYUTAILA.md)
- **其他规则书**：您自行准备的规则书（如 COC7、忍神等）版权归原作者所有，请勿上传到公开仓库。仅使用有明确开放许可的规则书作为示例数据。

## 声明

本项目为**个人学习项目**（非商业用途）。AI 辅助编码、模型调用与免责条款详见 [AI-DECLARATION.md](AI-DECLARATION.md)。

## 项目结构

```
ruleReader/
├── config.py            # 配置（分块/嵌入/检索/Reranker/术语）
├── requirements.txt     # 依赖
├── LICENSE              # 代码开源许可证
├── AI-DECLARATION.md    # AI 辅助编码声明
├── LICENSES/            # 示例数据许可声明（ARKNIGHTS/XINGYUTAILA）
├── core/                # 核心逻辑
│   ├── pdf_loader.py    #   解析
│   ├── chunker.py       #   分块
│   ├── indexer.py       #   FAISS + BM25 索引
│   ├── retriever.py     #   混合检索 + RRF
│   ├── reranker.py      #   Reranker 精排
│   ├── terms.py         #   术语索引
│   └── evaluate.py      #   评测工具
├── service/             # 服务层
├── interfaces/          # 接口
├── app/                 # Streamlit Web 前端demo
├── benchmarks/          # 测试集
├── script/              # 测试脚本
├── data/                # 规则书 PDF（示例为 CC 许可的明日方舟TRPG/行于泰拉）
└── faiss_index/         # 生成的向量库
```

## 安装

```bash
# 1. 克隆仓库
git clone https://github.com/ghostdoglzd/TRPG-rule-RAG.git
cd TRPG-rule-RAG

# 2. 创建虚拟环境
uv venv .venv --python 3.11
uv pip install -r requirements.txt

# 3. 配置 API key（复制 .env.example 为 .env 并填入）
cp .env.example .env
```

`.env` 需要两个 key：
- `EMBEDDING_API_KEY`：用于 embedding
- `LLM_API_KEY`：用于 LLM 生成回答 / GM 裁决

> 注：本项目开发、测试使用的API如下
>| 模型类型 | 所用API |
>| --- | --- |
>| embedding | [bge-m3(硅基流动API)](https://cloud.siliconflow.cn/models?target=BAAI/bge-m3) |
>| LLM | [deepseek](https://deepseek.com/) |
>| reranker | [bge-reranker-v2-m3](https://cloud.siliconflow.cn/models?target=BAAI/bge-reranker-v2-m3)|



## 使用

### 1. 构建规则书索引

```bash
# 命令行（示例使用随仓库提供的明日方舟TRPG）
python -m interfaces.cli build data/明日方舟TRPG规则书v0.36.pdf --book 明日方舟TRPG
```

```python
# Python API
from service.index_manager import IndexManager
from config import DEFAULT_CONFIG
mgr = IndexManager(DEFAULT_CONFIG)
mgr.build_index_sync("data/明日方舟TRPG规则书v0.36.pdf", "明日方舟TRPG")
```

### 2. 检索

```bash
# 命令行检索
python -m interfaces.cli retrieve "如何创建干员" --book 明日方舟TRPG
```

```python
# Python API
from service.retrieve_service import RetrieveService
from config import DEFAULT_CONFIG
svc = RetrieveService(DEFAULT_CONFIG)
results = svc.retrieve_dicts("如何创建干员", book_name="明日方舟TRPG", top_k=5)
```

### 3. 启动 Web 前端

```bash
# Windows
run_app.bat
# 或
.venv\Scripts\python.exe -m streamlit run app/Home.py
```
然后，浏览器访问 http://localhost:8501

### 4. 启动 HTTP API

```bash
python -m interfaces.api   # 127.0.0.1:8000
```

#### HTTP API 端点一览

| 方法 | 路径 | 说明 | 请求参数 | 响应 |
|------|------|------|----------|------|
| GET | `/indexes` | 列出所有已建索引 | - | `{"books": [...]}` |
| GET | `/indexes/{book_name}` | 查询单本规则书索引信息 | 路径参数 `book_name` | 索引信息对象 |
| POST | `/indexes/build` | 构建索引（异步） | Body: `{"file_path": "...", "book_name": "..."}` | `{"task_id": "...", "status": "pending"}` |
| GET | `/indexes/tasks/{task_id}` | 查询构建任务进度 | 路径参数 `task_id` | `{"status": "...", "progress": ...}` |
| DELETE | `/indexes/{book_name}` | 删除索引 | 路径参数 `book_name` | `{"deleted": "..."}` |
| GET | `/retrieve` | 混合检索 | Query: `query`(必填)、`book`、`top_k`(默认5)、`mode`(默认 rule) | `{"query": "...", "book": "...", "results": [...]}` |
| GET | `/health` | 健康检查 | - | `{"status": "ok", "books": [...]}` |

> `mode` 取值：`rule` / `judge` / `quote` / `narrative`。

### 5. 启动 MCP Server

```bash
python -m interfaces.mcp_server   # stdio 传输
```

#### MCP 工具一览

| 工具名 | 说明 | 参数 |
|--------|------|------|
| `rule_list_indexes` | 列出所有已建索引的规则书 | - |
| `rule_build_index` | 上传规则书构建索引（返回 task_id） | `file_path`、`book_name` |
| `rule_build_status` | 查询索引构建任务进度 | `task_id` |
| `rule_book_info` | 查询某本规则书的信息 | `book_name` |
| `rule_delete_index` | 删除索引 | `book_name` |
| `rule_retrieve` | 混合检索（GM 主持 / 规则问答核心工具） | `query`、`book`(可选)、`top_k`(默认5)、`mode`(默认 rule) |
| `rule_quote` | 精确查规则原文（含出处） | `query`、`book`(可选)、`top_k`(默认3) |

## 评测

评测工具基于 `core/evaluate`（提供 Recall@k / MRR / 分类别统计）。`script/evaluate.py` 读取 `benchmarks/test_set.json` 测试数据，评测指定规则书的检索效果。

```bash
# 评测已建索引的规则书
python script/evaluate.py

# 若向量库不存在，先构建再评测
python script/evaluate.py build
```

> 适配其他规则书：修改 `script/evaluate.py` 顶部的 `PDF_PATH` / `BOOK_NAME` / `TEST_SET` 常量，并编辑 `benchmarks/test_set.json` 中的查询和期望命中值。

实测效果（《明日方舟TRPG》，`benchmarks/test_set.json` 84 条查询，Recall@5）：

| 规则书 | 测试集 | Recall@5 | MRR |
|--------|--------|----------|-----|
| 明日方舟TRPG | 84 条（6 个类别） | 100% | 0.979 |

分类别命中率：创建 10/10、能力 10/10、判定 6/6、战斗 41/41、源石 8/8、装备 9/9（均 100%）。

> 测试数据由随仓库提供的《明日方舟 TRPG》（CC BY-NC-SA 4.0 许可）构建并评测，可直接复现。

## 技术栈

PyMuPDF · LangChain · FAISS · rank-bm25 · 硅基流动(bge-m3) · DeepSeek · FastAPI · MCP SDK · Streamlit
