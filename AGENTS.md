# AGENTS.md — AI 协作与仓库操作必读规范

> **适用对象**：本仓库所有协作者及其使用的 AI 编程助手。  
> **执行原则**：在修改任何代码或执行任何 `git` 命令前，必须先完整阅读本文件、`CONTRIBUTING.md` 和 `.gitignore`。

---

## 1. GitHub 操作硬性红线

1. **严禁直接向 `main` 分支 `push` 或 `force push`**；所有变更必须走短生命周期分支 + Pull Request（PR）合并。
2. **严禁提交禁入文件**（禁止使用 `git add -f` 绕过 `.gitignore`）：
   - 模型权重与检查点：`*.ckpt`、`*.safetensors`、`*.bin`、`*.pth`、`*.pt`、`*.onnx` 等
   - 数据集与批量实验图片：`data/clean_faces/`、`outputs/protected/`、`outputs/purified/`、`outputs/attacks/`
   - 第三方开源代码副本：`third_party/*`（仅保留 `third_party/README.md`）
   - 大体积文档/音视频/压缩包：`*.pdf`、`*.pptx`、`*.docx`、`*.mp4`、`*.zip`
   - 密钥与私有凭据：`.env`、Token、个人密码
   - 带输出大图的 `.ipynb`（提交前必须 **Clear All Outputs**）
3. **单文件建议不超过 5 MB**；若误将大文件加入暂存区，立即 `git reset HEAD <file>`，若误提交至本地历史（尚未推送），立即撤回提交并清理，切勿直接覆盖提交掩盖。
4. **严禁私自修改受保护的公共契约文件**（见 `.github/CODEOWNERS`）：
   - `src/defenses/base.py`、`src/attacks/base.py`、`src/evaluation/base.py`
   - `src/common/`、`configs/*.yaml`
   - `src/*/__init__.py`（**极易发生合并冲突，各模块一律直接 `from src.pkg.module import ...`，不要自行修改 `__init__.py`**，由 `@kipul8` 在 PR 集成时统一维护导出）
   - `.gitignore`、`CONTRIBUTING.md`、`AGENTS.md`、`requirements.txt`、`.github/`

---

## 2. 模块 A / B / C / D 文件边界（物理隔离，兼顾开发灵活性）

团队采用 **A / B / C / D 四模块并行开发**（核心业务 `.py` 文件零重叠）。当你接到“完成模块 X 任务”的指令时，请遵守以下边界原则：

- **严禁修改其他模块清单内的文件**；
- **允许灵活新增辅助文件**：可以在 `tests/`、`notebooks/`、`outputs/metrics/` 以及本模块专属子文件/调试脚本（如 `mock_backend.py`）内自由新增；
- **受保护公共文件**：如需改动 `requirements.txt`、`configs/*.yaml` 或 `src/*/base.py`，请先告知 `@kipul8` 并在 PR 描述中说明原因。

| 模块编号 | 推荐分支前缀 | 核心负责的新建文件清单 | 核心衔接约定 |
| :---: | :--- | :--- | :--- |
| **模块 A**<br>基座复现 + 数据 + 仓库统筹 | `feat/a-*` | `scripts/prepare_dataset.py`<br>`src/defenses/void_wrapper.py`<br>`src/defenses/photoguard_baseline.py` | 继承 `BaseDefense`；产出统一 36 张测试集规则 |
| **模块 B**<br>身份破坏 + 掩膜 + 总集成 | `feat/b-*` | `src/defenses/face_align_impl.py`<br>`src/defenses/id_loss.py`<br>`src/defenses/jnd_mask.py`<br>`src/defenses/void_guard.py` | 实现 `DifferentiableFaceAligner` 与 `BaseDefense`；通过可选导入调用模块 C 的 `eot_transforms.py` |
| **模块 C**<br>抗压缩 EoT + 重绘/换脸 + 指标 | `feat/c-*`<br>`exp/c-*` | `src/defenses/eot_transforms.py`<br>`src/evaluation/social_purify.py`<br>`src/attacks/run_inpaint_sdedit.py`<br>`src/attacks/run_faceid_swap.py`<br>`src/evaluation/visual_metrics.py`<br>`src/evaluation/defense_metrics.py` | 继承 `BaseAttackRunner` / `BaseSocialChannel`；向模块 B 暴露 `SocialEoTTransform` |
| **模块 D**<br>LoRA/迁移 + 绘图 + 演示 + 文档 | `feat/d-*`<br>`docs/d-*` | `src/attacks/run_lora_mimicry.py`<br>`src/attacks/run_transfer_sd21.py`<br>`src/evaluation/plot_figures.py`<br>`src/demo/app_gradio.py` | 继承 `BaseAttackRunner`；Demo 前期支持 Mock 占位，后期无缝接模块 A/B/C |

> **跨模块全接口契约（无需提前讨论，直接照表实现）**：全部类/函数签名、全局枚举取值（`method`/`mode`/`channel`/`attack_type`）、落盘路径、`landmarks.json`、4 张汇总 CSV 列名及 `manifest.json` Schema 均已在 **`工作文档.md` 第 5 节** 一次性锁定，开发时严格对照该节实现。
>
> **最关键衔接（模块 B ↔ 模块 C）**：`src/defenses/eot_transforms.py` 暴露 `SocialEoTTransform`，提供：
> - `apply(self, x: torch.Tensor) -> torch.Tensor`（输入输出均保持 `[B, 3, H, W]`、`float32`、`[0.0, 1.0]`，经 STE 保留梯度）
> - `sample_batch(self, x: torch.Tensor, num_samples: int = 2) -> list[torch.Tensor]`

---

## 3. AI 执行 Git 提交与同步标准步骤

1. **开工前先拉最新 `main` 并切短分支**：
   ```bash
   git fetch origin
   git checkout main
   git pull origin main
   git checkout -b feat/<module>-<short-task>   # 例：feat/b-id-loss
   ```
2. **提交前必做边界检查**：
   ```bash
   git status
   git diff --stat
   ```
   确认：仅改动自己模块边界内的文件；无权重、图片、大文件、带输出 Notebook；代码无语法错误。
3. **按 Conventional Commits 提交并推送功能分支**：
   ```bash
   git add <具体文件路径>   # 避免盲目 git add .
   git commit -m "feat(b): 实现可微多代理身份破坏损失 id_loss"
   git push -u origin feat/b-id-loss
   ```
4. **PR 提示落后 `main` 或有冲突时**：
   - **默认推荐 `merge`（免 force push，最不易卡死）**：
     ```bash
     git fetch origin
     git merge origin/main
     # 若有冲突：编辑冲突文件 -> git add <file> -> git commit
     git push
     ```
   - **可选 `rebase`（仅熟悉线性历史时使用）**：
     ```bash
     git fetch origin
     git rebase origin/main
     # 若有冲突且处理不动，立即回退并改用上面的 merge：git rebase --abort
     git push --force-with-lease
     ```
   **严禁**使用不带 `--force-with-lease` 的 `git push --force`。
5. **合并完成后的清理**：
   ```bash
   git checkout main
   git pull origin main
   git branch -d feat/b-id-loss
   ```
