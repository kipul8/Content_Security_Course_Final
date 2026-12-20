# VOID-Guard：面向生成式恶意编辑与换脸的图像主动免疫系统

> 2026 年秋季《内容安全》课程实践项目  
> 小组成员：林俊安、王念晨、范子睿、姚冬晨

---

## 1. 项目简介

**VOID-Guard** 是一套面向公开人像照片的**事前主动免疫防护系统**。系统在图像公开发布前，于本地留存无损原图，同时向待发布副本注入肉眼几乎不可察觉的对抗保护层，以从源头瓦解三类常见生成式 AI 滥用威胁：

1. **恶意局部重绘与图生图编辑**（Stable Diffusion Inpainting / SDEdit）
2. **小样本个性化身份克隆**（DreamBooth / LoRA 微调）
3. **单图零样本 AI 换脸 / 身份注入**（IP-Adapter-FaceID / InstantID 等外部人脸编码器管线）

本项目以 USENIX Security 2026 前沿通用扩散防伪框架 **VOID**（`arXiv:2606.12263`）为语义破坏底座，重点补齐其在真实社交落地中的两项核心缺口：
- **跨架构多模型人脸身份破坏（$\mathcal{L}_{\text{ID}}$ + Face-Aware HGPM）**：联合 `IR-SE50 (ArcFace)`、`FaceNet`、`CLIP` 可微代理编码器，阻断绕过 VAE 主路的单图换脸“侧门”，并在未参与优化的黑盒 `InsightFace` 上验证迁移防御力；
- **社交信道可微抗压缩增强（Social-Channel EoT + STE）**：在优化闭环内引入真实 JPEG 压缩（直通估计器 STE）、随机缩放与轻度高斯模糊（并保留 25% 无损直通通道），抵御微信、微博等平台的自动压缩“洗盾”；
- **三档隐形强度自适应控制**：提供轻度隐形（`8/255`）、均衡免疫（`12/255`）、强力抗洗（`16/255`）三档配置及 Gradio 三标签页交互演示系统。

---

## 2. 仓库目录结构

```text
.
├── .github/                      # GitHub PR 模板与 CODEOWNERS 契约保护规则
├── configs/                      # 实验与模型统一超参配置（YAML）
│   ├── void_base.yaml            # VOID 原版复现基准配置
│   ├── void_guard_modes.yaml     # VOID-Guard 三档强度与模块开关配置
│   └── eval_protocol.yaml        # 攻防实验与社交退化评测统一协议
├── src/                          # 核心源代码（统一包入口）
│   ├── common/                   # 图像张量 I/O、随机种子、可微人脸对齐契约
│   ├── defenses/                 # 主动免疫算法（BaseDefense 契约、基线与 VOID-Guard）
│   ├── attacks/                  # 三类攻击验证管线（Inpainting / LoRA / FaceID）
│   ├── evaluation/               # 社交退化模拟、7 项量化指标与图表绘制
│   └── demo/                     # Gradio 交互式演示平台
├── notebooks/                    # 分阶段执行脚本（提交前须清空输出）
├── data/                         # 本地数据集目录（图像文件已被 .gitignore 忽略）
├── outputs/                      # 本地实验输出目录（仅允许提交 metrics/*.csv）
├── third_party/                  # 第三方基线参考代码挂载目录（不直接提交）
├── requirements.txt              # 核心 Python 依赖清单
├── CONTRIBUTING.md               # GitHub 分支规范、PR 流程与提交边界说明
├── AGENTS.md                     # AI 协作必读规范与模块 A/B/C/D 文件边界
├── 技术文档.md                    # 系统架构、数学建模、接口契约与实验设计文档
└── 工作文档.md                    # 阶段里程碑、均衡四模块分工与协作执行文档
```

---

## 3. 环境初始化

建议使用 **Python 3.10+** 与支持 CUDA 的 PyTorch 环境：

```bash
# 1. 克隆仓库
git clone https://github.com/kipul8/Content_Security_Course_Final.git
cd Content_Security_Course_Final

# 2. 创建并激活虚拟环境（示例使用 venv）
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. 安装依赖（请根据本机 CUDA 版本预先安装匹配的 torch/torchvision）
pip install -r requirements.txt
```

基础骨架自检（确认包路径与 YAML 配置正常加载）：

```bash
python -c "from src.defenses.base import ProtectorConfig; print(ProtectorConfig.from_yaml('configs/void_guard_modes.yaml', mode='balanced'))"
```

---

## 4. 核心文档索引

- 📐 **技术设计文档**：[技术文档.md](技术文档.md)（原理公式、架构设计、接口契约、实验矩阵）
- 📋 **工作执行文档**：[工作文档.md](工作文档.md)（阶段里程碑、任务拆解、贡献台账、风险预案）
- 🛡️ **GitHub 协作规范**：[CONTRIBUTING.md](CONTRIBUTING.md)（分支策略、提交边界、冲突处理、PR 评审规则）
- 🤖 **AI 协作入口**：[AGENTS.md](AGENTS.md)（模块 A/B/C/D 唯一文件边界与 AI 标准 Git 指令）

---

## 5. 合规与伦理声明

本项目仅用于学术研究与课程内容安全教学实践。所有实验仅使用公开学术数据集（CelebA-HQ / VGGFace2 / WikiArt）及团队成员本人自愿授权样本，严禁用于未经授权的隐私数据采集或任何恶意伪造用途。
