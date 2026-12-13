# 本地数据集目录（图像文件已被 .gitignore 屏蔽，严禁提交至 GitHub）

请按如下目录结构在本地准备测试数据集（统一裁剪对齐为 `512x512` 无损 PNG）：

```text
data/
├── clean_faces/
│   ├── id_01/
│   │   ├── img_01.png
│   │   └── ... (img_06.png)
│   └── ... (id_06/)
├── clean_art/              # 可选：画风版权保护扩展样本
└── demo_cache/             # 本地缓存的预渲染 LoRA 演示对比图
```

数据来源请严格遵守公开学术数据集规范（CelebA-HQ / VGGFace2 / WikiArt）及伦理要求。
