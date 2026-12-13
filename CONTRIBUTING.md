# GitHub 协作与提交边界规范（CONTRIBUTING）

本文档约定本仓库的 **GitHub 提交边界、分支模型、代码评审与接口契约保护规则**，请所有协作者在首次提交前仔细阅读并严格遵守。

---

## 1. 提交边界红线（什么进 GitHub，什么绝不提交）

GitHub 仓库的核心定位是**轻量化版本控制源代码、配置、文档与结构化指标结果**，不是大文件网盘。

### ✅ 允许提交至 GitHub
- `src/` 下所有 `.py` 源代码与接口定义
- `configs/` 下所有 `.yaml` / `.json` 配置文件
- `notebooks/` 下 `.ipynb` 文件（**提交前务必执行 `Clear All Outputs`，禁止携带内嵌 Base64 大图**）
- `outputs/metrics/` 下的轻量化定量汇总文件（`.csv`、`.json`，单文件建议 < 1 MB）
- 项目文档（`README.md`、`CONTRIBUTING.md`、`技术文档.md`、`工作文档.md`）与 `.github/` 模板

### ❌ 严禁提交至 GitHub（已在 `.gitignore` 屏蔽，切勿使用 `git add -f` 强行绕过）
- **模型权重与检查点**：`*.ckpt`、`*.safetensors`、`*.bin`、`*.pth`、`*.pt`、`*.onnx` 等
- **数据集与批量实验图片**：`data/clean_faces/`、`outputs/protected/`、`outputs/purified/`、`outputs/attacks/`
- **第三方开源仓库源码副本**：`third_party/` 下的外部克隆目录（只维护 `third_party/README.md` 记录来源与版本）
- **大体积二进制文档与音视频**：`*.pdf`、`*.pptx`、`*.docx`、`*.mp4`、`*.zip` 等
- **密钥与私有凭据**：`.env`、HuggingFace Token、个人本地路径配置

> **单文件体积红线**：任何单次提交的文件原则上不得超过 **5 MB**（GitHub 在 50 MB 发出警告、100 MB 直接拒绝推送）。如误提交大文件，请立即在推送前执行 `git reset` 撤回，切勿直接覆盖提交导致大文件残留在 Git 历史对象中。

---

## 2. 分支管理与协作工作流

采用 **受保护主干（`main`）+ 短生命周期功能分支（Feature Branch）+ Pull Request** 模式：

1. **禁止直接向 `main` 分支 `push` 或 `force push`**；`main` 必须始终保持可导入、配置合法、无语法错误。
2. **按任务切短分支，完成小闭环立即合入**（避免多人开长分支憋一周再合并引发大冲突）：
   - `feat/<module>`：新功能模块（如 `feat/void-repro`、`feat/id-loss`、`feat/social-eot`、`feat/gradio-demo`）
   - `exp/<name>`：实验脚本与评测逻辑（如 `exp/attack-eval`、`exp/ablation-plots`）
   - `fix/<issue>`：缺陷修复（如 `fix/face-align-crop`）
   - `docs/<topic>`：文档更新（如 `docs/update-readme`）
3. **每日开工前同步主干**：
   ```bash
   git fetch origin
   git rebase origin/main   # 或 git merge origin/main
   ```
4. **物理目录隔离，降低冲突**：不同模块尽量只修改各自对应目录（`defenses/`、`attacks/`、`evaluation/`、`demo/`），避免无关改动顺手格式化他人文件。

---

## 3. 公共契约保护规则

以下文件属于全队依赖的**核心接口与仓库治理契约**，任何修改必须提前在群内同步，并经仓库管理者在 PR 中 Review 批准后方可合入 `main`：
- `src/defenses/base.py`（`ProtectorConfig`、`ProtectionResult`、`BaseDefense` 签名）
- `src/attacks/base.py` 与 `src/evaluation/base.py`
- `src/common/io_utils.py` 与 `src/common/face_align.py`
- `configs/*.yaml` 中的公共字段名与默认协议
- `.gitignore`、`requirements.txt`、`CONTRIBUTING.md`、`.github/CODEOWNERS`

---

## 4. Commit Message 规范

统一采用简洁的 Conventional Commits 前缀，便于追溯与整理终期贡献记录：

```text
<type>(<scope>): <简明中文或英文说明>
```

常用 `<type>`：
- `feat`: 新增算法模块、攻击脚本或演示功能（如 `feat(defenses): 实现 STE 真实 JPEG 社交信道 EoT 模块`）
- `fix`: 修复 Bug 或显存/路径问题（如 `fix(align): 修复非正方形人脸框仿射对齐偏移`）
- `exp`: 新增评测脚本、配置调整或提交汇总 CSV（如 `exp(eval): 更新 6-ID 社交压缩鲁棒性指标表`）
- `refactor`: 重构代码结构（不改变外部接口契约）
- `docs`: 更新 README、技术文档或工作文档
- `chore`: 更新依赖、`.gitignore` 或 GitHub 配置

---

## 5. Pull Request（PR）自检要求

发起 PR 合并到 `main` 时，请完整填写 `.github/pull_request_template.md` 并确保：
1. 本次变更聚焦单一任务，关联对应任务号（如 `T1.4`）；
2. 已在本地/测试环境执行基础导入与语法检查无报错；
3. 未包含任何模型权重、数据集图片或带大输出图片的 Notebook；
4. 至少获得 **1 名协作者（涉及契约文件需仓库管理者）Approve** 后再使用 **Squash and merge** 或 **Merge pull request** 合入。

---

## 6. 仓库管理者 GitHub 网页端初始保护设置清单

完成首次推送 `main` 后，建议仓库管理者在 GitHub 仓库页面 `Settings → Branches` 立即配置 `main` 分支保护规则：
- [ ] **Require a pull request before merging**（强制通过 PR 合并，禁止直接 push）
- [ ] **Require approvals**：至少 `1` 人审核通过
- [ ] **Require review from Code Owners**（启用 `.github/CODEOWNERS` 保护契约文件）
- [ ] **Do not allow bypassing the above settings**（可选：防止误操作直推）
- [ ] 保持 **Allow force pushes** 与 **Allow deletions** 处于关闭状态
