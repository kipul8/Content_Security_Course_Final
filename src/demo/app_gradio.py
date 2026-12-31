"""VOID-Guard Gradio 三标签页演示平台。

对应任务：工作文档.md T4.1（模块 D）。
`build_demo_app(use_mock=True)` 无需 GPU / 权重即可点通全部交互；
`use_mock=False` 时接入模块 A/B/C 的真实类，缺失模块会给出明确提示。

启动示例：
    python -m src.demo.app_gradio --mock
    python -m src.demo.app_gradio --share
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.attacks.d_runtime import clear_cuda_cache
from src.demo.d_backend import (
    RUN_LOCK,
    gallery_choices,
    list_quick_portraits,
    protect_image,
    render_gallery,
    run_attack_demo,
)

INPAINT_PROMPTS = [
    "a photo of the person wearing clown makeup",
    "a photo of the person standing in a crowded dark bar at night",
    "a candid photo of the person crying in the rain",
]
FACEID_PROMPTS = [
    "portrait photo of a person in a formal suit, studio lighting",
    "photo of a person sitting in a busy restaurant, realistic",
    "closeup portrait of a person at night under neon lights",
]


def _require_gradio():
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError("演示系统需要 gradio>=4.20.0，请先 pip install -r requirements.txt") from exc
    _patch_gradio_bool_schema()
    return gr


def _patch_gradio_bool_schema() -> None:
    """兼容 Gradio 4.x + 新版 Pydantic：JSON Schema 里 additionalProperties 可能是 bool。"""
    try:
        import gradio_client.utils as client_utils
    except ImportError:
        return
    if getattr(client_utils, "_void_guard_bool_schema_patched", False):
        return

    original_get_type = client_utils.get_type
    original_convert = client_utils._json_schema_to_python_type

    def safe_get_type(schema):
        if not isinstance(schema, dict):
            return "Any"
        return original_get_type(schema)

    def safe_convert(schema, defs=None):
        if isinstance(schema, bool) or schema is None:
            return "Any"
        return original_convert(schema, defs)

    client_utils.get_type = safe_get_type
    client_utils._json_schema_to_python_type = safe_convert
    client_utils._void_guard_bool_schema_patched = True


def _locked(fn):
    def wrapper(*args, **kwargs):
        if not RUN_LOCK.acquire(blocking=False):
            raise RuntimeError("当前已有任务在运行，请等待完成后再点击。")
        try:
            return fn(*args, **kwargs)
        finally:
            clear_cuda_cache()
            RUN_LOCK.release()

    return wrapper


def build_demo_app(use_mock: bool = False, demo_cache_dir: str = "data/demo_cache") -> Any:
    """构建 3-Tab Gradio 应用。返回 gr.Blocks。"""
    gr = _require_gradio()
    portraits = list_quick_portraits()
    choices = gallery_choices(demo_cache_dir)
    mode_note = "当前为 Mock 模式：界面可完整点击，输出仅用于演示流程，不是真实实验结果。" if use_mock else (
        "当前为真实模式：将按已合入模块调用 VOID / PhotoGuard / VOID-Guard 与攻击管线。"
    )

    @_locked
    def _protect(image, mode, base_method, use_id_loss, use_eot):
        return protect_image(image, mode, base_method, use_id_loss, use_eot, use_mock=use_mock)

    @_locked
    def _attack(clean, protected, prompt, scene, simulate_social):
        return run_attack_demo(clean, protected, prompt, scene, simulate_social, use_mock=use_mock)

    def _gallery(identity_id, channel, attack_type):
        return render_gallery(demo_cache_dir, identity_id, channel, attack_type)

    def _fill_prompt(scene):
        return INPAINT_PROMPTS[0] if scene == "inpaint_sdedit" else FACEID_PROMPTS[0]

    blocks_kwargs: dict[str, Any] = {"title": "VOID-Guard Demo"}
    gradio_major = int(str(getattr(gr, "__version__", "4")).split(".", maxsplit=1)[0])
    if gradio_major < 6:
        blocks_kwargs["theme"] = gr.themes.Soft()
    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            "# VOID-Guard 交互演示\n"
            "面向生成式恶意编辑与换脸的图像主动免疫系统。"
            "原图留在本地，公开发布的是加盾副本。\n\n"
            f"**{mode_note}**"
        )
        protected_state = gr.State(None)
        clean_state = gr.State(None)

        with gr.Tab("1. 人像一键主动免疫"):
            with gr.Row():
                with gr.Column():
                    input_image = gr.Image(type="pil", label="上传人像", height=320)
                    with gr.Row():
                        quick_btns = [
                            gr.Button(f"快捷样本 {idx + 1}", size="sm") for idx in range(3)
                        ]
                    base_method = gr.Radio(
                        choices=[("PhotoGuard", "photoguard"), ("VOID 原版", "void"), ("VOID-Guard / 消融", "void_guard")],
                        value="void_guard",
                        label="防护方法",
                    )
                    mode = gr.Radio(
                        choices=[("轻度隐形 8/255", "light"), ("均衡免疫 12/255", "balanced"), ("强力抗洗 16/255", "strong")],
                        value="balanced",
                        label="防护档位",
                    )
                    use_id_loss = gr.Checkbox(value=True, label="开启防单图换脸 L_ID")
                    use_eot = gr.Checkbox(value=True, label="开启抗社交压缩 EoT")
                    protect_btn = gr.Button("一键加盾", variant="primary")
                with gr.Column():
                    clean_view = gr.Image(type="pil", label="原图（本地留存）", height=240)
                    protected_view = gr.Image(type="pil", label="免疫发布图", height=240)
                    heatmap_view = gr.Image(type="pil", label="10× 扰动热力图", height=240)
                    metrics_box = gr.Textbox(label="画质指标", lines=6)
                    download_file = gr.File(label="下载免疫发布图")

            def _load_quick(index: int):
                return portraits[index][1]

            for idx, btn in enumerate(quick_btns):
                btn.click(lambda i=idx: _load_quick(i), outputs=input_image)

            def _protect_and_pack(image, mode, base_method, use_id_loss, use_eot):
                clean, protected, heatmap, card = _protect(image, mode, base_method, use_id_loss, use_eot)
                tmp = Path("outputs") / "demo_runtime"
                tmp.mkdir(parents=True, exist_ok=True)
                out_path = tmp / "protected_demo.png"
                protected.save(out_path)
                return clean, protected, heatmap, card, str(out_path), clean, protected

            protect_btn.click(
                _protect_and_pack,
                inputs=[input_image, mode, base_method, use_id_loss, use_eot],
                outputs=[
                    clean_view,
                    protected_view,
                    heatmap_view,
                    metrics_box,
                    download_file,
                    clean_state,
                    protected_state,
                ],
            )

        with gr.Tab("2. 实时攻防演练靶场"):
            gr.Markdown("先在 Tab 1 完成加盾。本页对比未保护原图与保护图在同一攻击下的结果。")
            with gr.Row():
                scene = gr.Radio(
                    choices=[("场景 A：恶意局部 P 图", "inpaint_sdedit"), ("场景 B：黑盒 FaceID 换脸", "faceid_swap")],
                    value="inpaint_sdedit",
                    label="攻击场景",
                )
                simulate_social = gr.Checkbox(value=False, label="先模拟微信转发压缩 (Resize + JPEG Q=75)")
            prompt = gr.Textbox(value=INPAINT_PROMPTS[0], label="攻击 Prompt", lines=2)
            fill_btn = gr.Button("填入预设 Prompt")
            attack_btn = gr.Button("运行攻防对比", variant="primary")
            with gr.Row():
                atk_clean = gr.Image(type="pil", label="未保护原图遭攻击", height=320)
                atk_prot = gr.Image(type="pil", label="保护图遭攻击", height=320)
            attack_note = gr.Textbox(label="判定与 ISM", lines=4)
            fill_btn.click(_fill_prompt, inputs=scene, outputs=prompt)
            scene.change(_fill_prompt, inputs=scene, outputs=prompt)
            attack_btn.click(
                _attack,
                inputs=[clean_state, protected_state, prompt, scene, simulate_social],
                outputs=[atk_clean, atk_prot, attack_note],
            )

        with gr.Tab("3. LoRA 画廊与实验看板"):
            gr.Markdown(
                "LoRA 微调需要数分钟，答辩现场不现场训练。"
                "本页读取 `data/demo_cache/` 预计算结果；若缓存尚未生成，只显示占位图。"
            )
            with gr.Row():
                gal_id = gr.Dropdown(choices=choices["ids"], value=choices["ids"][0], label="人物 ID")
                gal_channel = gr.Dropdown(
                    choices=choices["channels"],
                    value=choices["channels"][0],
                    label="社交信道",
                )
                gal_attack = gr.Dropdown(
                    choices=choices["attacks"],
                    value=choices["attacks"][0],
                    label="攻击类型",
                )
            refresh_btn = gr.Button("刷新画廊")
            with gr.Row():
                gal_clean = gr.Image(type="pil", label="原图", height=220)
                gal_prot = gr.Image(type="pil", label="保护图", height=220)
            with gr.Row():
                gal_atk_clean = gr.Image(type="pil", label="未保护攻击结果", height=220)
                gal_atk_void = gr.Image(type="pil", label="VOID 攻击结果", height=220)
                gal_atk_guard = gr.Image(type="pil", label="VOID-Guard 攻击结果", height=220)
            gal_note = gr.Textbox(label="条目说明", lines=4)
            gallery_outputs = [gal_clean, gal_prot, gal_atk_clean, gal_atk_void, gal_atk_guard, gal_note]
            refresh_btn.click(_gallery, inputs=[gal_id, gal_channel, gal_attack], outputs=gallery_outputs)
            demo.load(_gallery, inputs=[gal_id, gal_channel, gal_attack], outputs=gallery_outputs)

        gr.Markdown(
            "伦理声明：本演示仅用于课程内容安全教学，样本来自公开数据集或示意图。"
            "系统针对生成式 AI 编辑 / 换脸，不能防御传统手工 PS。"
        )
    return demo


def launch_demo(
    use_mock: bool = True,
    demo_cache_dir: str = "data/demo_cache",
    share: bool = False,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
) -> None:
    gr = _require_gradio()
    app = build_demo_app(use_mock=use_mock, demo_cache_dir=demo_cache_dir)
    app.queue()
    launch_kwargs: dict[str, Any] = {
        "share": share,
        "server_name": server_name,
        "server_port": server_port,
    }
    gradio_major = int(str(getattr(gr, "__version__", "4")).split(".", maxsplit=1)[0])
    if gradio_major >= 6:
        launch_kwargs["theme"] = gr.themes.Soft()
    app.launch(**launch_kwargs)


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch VOID-Guard Gradio demo (Module D).")
    parser.add_argument("--mock", action="store_true", help="Use mock backend without GPU weights.")
    parser.add_argument("--real", action="store_true", help="Call real A/B/C modules when available.")
    parser.add_argument("--demo-cache-dir", default="data/demo_cache")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    args = parser.parse_args(argv)
    use_mock = True if args.mock or not args.real else False
    launch_demo(
        use_mock=use_mock,
        demo_cache_dir=args.demo_cache_dir,
        share=args.share,
        server_name=args.server_name,
        server_port=args.server_port,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
