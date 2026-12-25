# YuGoAI Reading Desk

> 面向大模型训练研究员的**极简每日信息聚合 + 开源账本**——自动追踪最新开源模型、开源数据、训练方法/算法、开源评测集与社区热议，生成单文件自包含静态网页，打开即读。

单文件自包含 HTML · 明暗主题自适应 · 零第三方依赖（仅需 Python 3 与 Node.js）

---

## 核心功能

- **今日前沿**：单栏极简阅读流（≤40 条/日），顶部聚合可直达原文的「今日要点」与 15 天滚动「近期热议」，跨源重复事件自动折叠进「另见」。
- **开源表单**（四联子导航）：
  - **开源模型**：区分步长级开源（含已核验中间步检查点）与阶段级开源，支持按 LMArena Benchmark、发布时间、参数规模（`≤10B / 10B–50B / 50B–200B / >200B`）与近半年/3个月/1个月/15天时间窗筛选。
  - **开源数据**：覆盖预训练、中训、SFT 推理与 RL / Agent 数据集，并支持从近期 arXiv 方法论文 PDF 自动联动抽取配套 Hugging Face 数据集（未声明协议时诚实标注 `未声明`）。
  - **训练方法与算法**：按 `预训练 / 数据工程 / 中训 / SFT / RL / 训练系统` 6 阶段均衡覆盖近 6 个月一手论文与框架发布。
  - **开源评测集**：覆盖 6 类评测维度，诚实标注开源/需申请/未核验协议状态。
- **双阶段精选 + 确定性防幻觉校验**：Pass 1 相关性筛选 → Pass 2 中文导语与每日要点合成，配合严格的原文数字/基准/链接核验与可降级兜底机制。

---

## 快速安装与使用（安装时请先配置模型）

> **AI Agent 安装提示**：若由 AI Agent 协助安装，请先阅读 [AGENTS.md](AGENTS.md)——本仓库源码中**模型配置默认留空**，不含任何私人凭证或预设模型，安装时第一步需先配置模型。

仅需系统自带 Python 3 与 Node.js，无需 `pip` / `npm install`：

```bash
git clone https://github.com/yinniora/yugo-ai-desk.git
cd yugo-ai-desk

# ① 先配置模型（写入被 .gitignore 忽略的 .state/models.json）
mkdir -p .state
cp models.config.example.json .state/models.json
# 编辑 .state/models.json，填入 filterModel 与 synthModel
# （也可改用环境变量 YUGO_FILTER_MODEL / YUGO_SYNTH_MODEL）

# ② 一键拉取最新数据 + 精选 + 生成网页 + 全量校验
python3 fetch_sources.py && python3 curate_qoder.py && python3 build.py && python3 verify.py && node verify-ui.cjs

# ③ 本地浏览器打开生成的单文件网页
open site/index.html
```

> 若暂不配置模型或仅需离线/确定性兜底预览，运行 `python3 curate_qoder.py --skip-qoder` 即可正常构建。

### 自动发布与定时刷新（可选）
- **GitHub Pages**：在仓库 Settings → Pages 中选择 `GitHub Actions`，推送 `site/` 后即通过 `.github/workflows/pages.yml` 自动部署。
- **macOS 定时刷新**：复制 `com.yugo-ai-desk.publish.plist.example`，替换 `__PYTHON3__`、`__REPO_DIR__`、`__HOME__` 后安装到 `~/Library/LaunchAgents/`。

---

## 目录结构

| 文件 | 作用 |
|---|---|
| `AGENTS.md` | AI Agent 安装与初始化说明（安装时先配置模型、禁止提交私人配置） |
| `models.config.example.json` | 模型配置模板（复制到 `.state/models.json` 后填写） |
| `fetch_sources.py` | 多路采集：HF 实验室雷达、LMArena、arXiv 论文与 PDF 数据集联动、博客与社区 |
| `curate_qoder.py` | 两阶段筛选与中文合成、确定性防幻觉校验与诚实来源记录 |
| `build.py` / `template.html` / `styles.css` / `app.js` | 生成自包含单页 `site/index.html` 与构建指纹 `site/version.json` |
| `verify.py` / `verify-ui.cjs` | 自动化校验（反噪、防幻觉、开源协议、体积与 UI 单测） |
| `publish.py` | 本地一键刷新、校验与推送发布脚本 |

## License

MIT
