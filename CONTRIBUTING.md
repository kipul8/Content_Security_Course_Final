# GitHub 协作与提交边界规范（CONTRIBUTING）

本文档约定本仓库的 **GitHub 提交边界、分支模型、代码评审、冲突处理、AI 协作规范与接口契约保护规则**，请所有协作者（及各自使用的 AI 助手）在首次提交前仔细阅读并严格遵守。AI 助手速查入口见根目录 [AGENTS.md](AGENTS.md)。

---

## 1. 提交边界红线（什么进 GitHub，什么绝不提交）

GitHub 仓库的核心定位是**轻量化版本控制源代码、配置、文档与结构化指标结果**，不是大文件网盘。

### ✅ 允许提交至 GitHub
- `src/` 下所有 `.py` 源代码与接口定义
- `configs/` 下所有 `.yaml` / `.json` 配置文件
- `notebooks/` 下 `.ipynb` 文件（**提交前务必执行 `Clear All Outputs`，禁止携带内嵌 Base64 大图**）
- `outputs/metrics/` 下的轻量化定量汇总文件（`.csv`、`.json`，单文件建议 < 1 MB）
- 项目文档（`README.md`、`CONTRIBUTING.md`、`AGENTS.md`、`技术文档.md`、`工作文档.md`）与 `.github/` 模板

### ❌ 严禁提交至 GitHub（已在 `.gitignore` 屏蔽，切勿使用 `git add -f` 强行绕过）
- **模型权重与检查点**：`*.ckpt`、`*.safetensors`、`*.bin`、`*.pth`、`*.pt`、`*.onnx` 等
- **数据集与批量实验图片**：`data/clean_faces/`、`outputs/protected/`、`outputs/purified/`、`outputs/attacks/`
- **第三方开源仓库源码副本**：`third_party/` 下的外部克隆目录（只维护 `third_party/README.md` 记录来源与版本）
- **大体积二进制文档与音视频**：`*.pdf`、`*.pptx`、`*.docx`、`*.mp4`、`*.zip` 等
- **密钥与私有凭据**：`.env`、HuggingFace Token、个人本地路径配置

> **非入库交付物说明**：300 DPI 实验图表（PNG/PDF）、90 秒演示录屏（MP4）、终版报告（Word/PDF）与终期 PPT 等大体积文件默认不进入 GitHub，请统一通过团队共享网盘或微信群文件归档交付。
>
> **单文件体积红线**：任何单次提交的文件原则上不得超过 **5 MB**（GitHub 在 50 MB 发出警告、100 MB 直接拒绝推送）。如误提交大文件，请立即在推送前执行 `git reset` 撤回，切勿直接覆盖提交导致大文件残留在 Git 历史对象中。

---

## 2. 分支管理与协作工作流

采用 **受保护主干（`main`）+ 短生命周期功能分支（Feature Branch）+ Pull Request** 模式：

1. **禁止直接向 `main` 分支 `push` 或 `force push`**；`main` 必须始终保持可导入、配置合法、无语法错误。
2. **按模块与任务切短分支，完成小闭环立即合入**（避免多人开长分支憋一周再合并引发大冲突）：
   - `feat/<a|b|c|d>-<task>`：新功能模块（如 `feat/a-void-repro`、`feat/b-id-loss`、`feat/c-social-eot`、`feat/d-gradio-demo`）
   - `exp/<a|b|c|d>-<task>`：实验脚本、评测逻辑与指标 CSV（如 `exp/c-eval-metrics`、`exp/d-ablation-plots`）
   - `fix/<module>-<issue>`：缺陷修复（如 `fix/b-face-align-crop`）
   - `docs/<topic>`：文档更新（如 `docs/d-update-readme`）
3. **每日开工前同步主干 & PR 落后 `main` 时的冲突处理步骤**：
   - **默认推荐 `merge`（免 force push，课程协作最稳妥、不易卡死）**：
     ```bash
     git fetch origin
     git merge origin/main
     # 若出现冲突：打开标红文件保留有效代码并删除 <<<<<<< / ======= / >>>>>>> 标记
     git add <已解决冲突的文件>
     git commit
     git push
     ```
   - **进阶可选 `rebase`（保持提交线整洁）**：
     ```bash
     git fetch origin
     git rebase origin/main
     # 若无冲突，用安全更新推送：
     git push --force-with-lease
     # 若冲突复杂卡住，随时执行下方命令无损回退并改用上面的 merge：
     # git rebase --abort
     ```
     （**严禁**对任何分支使用无保护的 `git push --force`；**严禁**对 `main` 强制推送。）
   - 合并进 `main` 后，所有协作者立即切回 `main` 拉取最新代码并清理已合并旧分支：
     ```bash
     git checkout main && git pull origin main
     git branch -d <已合并的旧分支>
     ```
4. **物理目录隔离与防撞车规则**：
   - 严格按照 `工作文档.md` 与 `AGENTS.md` 中的 **模块 A / B / C / D 文件清单** 仅新增/修改各自负责的 `.py` 文件；
   - **`src/*/__init__.py` 统一由仓库管理者 `@kipul8` 维护**：各模块内部及跨模块调用一律直接写完整路径（如 `from src.defenses.id_loss import IdentityLoss`），不要各自修改 `__init__.py`，从根源消除最高频的合并冲突；
   - 汇总指标 CSV 按任务独立命名（如 `visual_metrics.csv`、`attack_eval.csv`、`social_robustness.csv`、`ablation.csv`），避免多人覆盖同一张表。

---

## 3. 公共契约保护规则

以下文件属于全队依赖的**核心接口、防冲突聚合文件与仓库治理契约**，任何修改必须提前在群内同步，并经仓库管理者在 PR 中 Review 批准后方可合入 `main`：
- `src/defenses/base.py`（`ProtectorConfig`、`ProtectionResult`、`BaseDefense` 签名）
- `src/attacks/base.py` 与 `src/evaluation/base.py`
- `src/*/__init__.py`（统一导出入口，防多人并行冲突）
- `src/common/io_utils.py` 与 `src/common/face_align.py`
- `configs/*.yaml` 中的公共字段名与默认协议
- `.gitignore`、`requirements.txt`、`CONTRIBUTING.md`、`AGENTS.md`、`.github/CODEOWNERS`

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
- [ ] **Do not allow bypassing the above settings**：**⚠️ 若 `.github/CODEOWNERS` 中仅配置了 `@kipul8` 一人，请勿勾选此项！** 因为 GitHub 不允许 PR 作者 Approve 自己的 PR，勾选后管理员自己修改 `configs/`、`requirements.txt`、`AGENTS.md` 或 `src/*/__init__.py` 时将无人可审、导致 PR 无法合并。如确需勾选不可绕过，请先在 `.github/CODEOWNERS` 中再添加至少 1 名队友共同担任 Code Owner。
- [ ] 保持 **Allow force pushes** 与 **Allow deletions** 处于关闭状态

---

## 7. 给 AI 编程助手的开箱即用协作提示词（复制即用）

团队成员主要借助 AI 编写代码与执行 Git 操作时，请在每次新开对话时直接发送以下提示词：

> “在修改代码或执行任何 Git 提交/推送前，先完整阅读仓库根目录的 `AGENTS.md`、`CONTRIBUTING.md` 和 `.gitignore`。我现在负责【模块 A/B/C/D】的任务，请严禁修改其他模块的文件，也不要私自修改 `base.py`、`src/common/`、`configs/` 和 `src/*/__init__.py`（可在 `tests/`、`notebooks/`、`outputs/metrics/` 或本模块辅助子文件内新增测试与调试脚本）；禁止直接 push 到 `main`，必须从最新 `origin/main` 切出短分支开发；提交时使用具体路径 `git add`（不要盲目 `git add .`），提交前检查不包含任何模型权重、数据集图片或带输出的 Notebook，并按 Conventional Commits 写提交信息。”

---

## 8. 误操作紧急撤回速查

- **误将禁入文件 `git add` 到暂存区（未 commit）**：
  ```bash
  git reset HEAD <误加文件路径>
  ```
- **误将大文件或受保护文件 `commit` 到本地分支（尚未 push）**：
  ```bash
  git reset --soft HEAD~1   # 保留代码修改，撤销本次 commit，剔除错误文件后重新提交
  ```
- **误在 `main` 分支上直接写了改动（尚未 push）**：
  ```bash
  git checkout -b feat/<module>-<task>   # 把改动带到新建功能分支，之后切回 main 重置
  ```
