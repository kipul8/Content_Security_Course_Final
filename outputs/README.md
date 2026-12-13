# 实验输出目录（图片产物不提交 GitHub，仅追踪轻量指标汇总 CSV）

目录约定：

```text
outputs/
├── protected/{method}/{mode}/id_xx/img_yy.png    # 受保护图（本地，不入 Git）
├── purified/{channel}/{method}/{mode}/...        # 社交退化图（本地，不入 Git）
├── attacks/{attack_type}/...                     # 攻击生成图（本地，不入 Git）
└── metrics/                                      # 汇总指标 CSV / JSON（允许提交 GitHub）
```
