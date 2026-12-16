"""Gradio 介面：問答、檢索、最新論文三個分頁。處理邏輯在 backend.py。"""

from __future__ import annotations

from collections.abc import Sequence

import gradio as gr

from paper_radar.retrieval import all_spec_names
from paper_radar.web.backend import Backend

EXAMPLES = [
    "有哪些方法能讓語音情緒辨識不受 ASR 轉錄錯誤影響？",
    "語音大型語言模型如何評估副語言（paralinguistic）理解能力？",
    "What are recent approaches to emotion-controllable speech synthesis?",
]

CSS = """
.paper { border-bottom: 1px solid var(--border-color-primary); padding: 6px 0; }
.paper summary { cursor: pointer; list-style: none; }
.paper p { margin: 6px 0 4px 1.2em; font-size: 0.92em; }
"""


def build_app(
    backend: Backend,
    *,
    header: str,
    default_spec: str,
    tags: Sequence[str],
) -> gr.Blocks:
    specs = all_spec_names()
    with gr.Blocks(title="paper-radar") as demo:
        gr.Markdown(f"# paper-radar\n{header}")
        with gr.Tab("問答"):
            gr.Markdown(
                "根據檢索到的論文摘要回答，每個說法附 arXiv 出處；找不到佐證時會拒答。"
                "★ 表示回答有引用的論文，點標題展開摘要。"
            )
            with gr.Row():
                question = gr.Textbox(
                    label="問題（中英文皆可）", scale=5, placeholder="輸入問題後按 Enter"
                )
                ask_btn = gr.Button("提問", variant="primary", scale=1)
            with gr.Accordion("檢索設定", open=False), gr.Row():
                ask_spec = gr.Dropdown(specs, value=default_spec, label="檢索方式")
                ask_k = gr.Slider(
                    1, 10, value=backend.context_k, step=1, label="送進 LLM 的論文篇數"
                )
            gr.Examples(EXAMPLES, inputs=question)
            answer = gr.Markdown(label="回答")
            refs = gr.HTML(label="參考論文")
            ask_inputs = [question, ask_spec, ask_k]
            ask_btn.click(backend.ask, ask_inputs, [answer, refs])
            question.submit(backend.ask, ask_inputs, [answer, refs])

        with gr.Tab("檢索"):
            gr.Markdown("只做檢索、不經過 LLM。")
            with gr.Row():
                query = gr.Textbox(label="查詢", scale=5, placeholder="輸入關鍵字或句子後按 Enter")
                search_btn = gr.Button("檢索", variant="primary", scale=1)
            with gr.Row():
                search_spec = gr.Dropdown(specs, value=default_spec, label="檢索方式")
                search_k = gr.Slider(1, 50, value=10, step=1, label="篇數")
            results = gr.HTML()
            search_inputs = [query, search_spec, search_k]
            search_btn.click(backend.search, search_inputs, results)
            query.submit(backend.search, search_inputs, results)

        with gr.Tab("最新論文"):
            gr.Markdown("依 v1 投稿日由新到舊；標記是依 config.yaml 的關鍵字自動標註。")
            with gr.Row():
                tag = gr.Dropdown(["all", *tags], value="all", label="關鍵字標記")
                limit = gr.Slider(10, 200, value=30, step=10, label="篇數")
            recent = gr.HTML()
            tag.change(backend.recent, [tag, limit], recent)
            limit.release(backend.recent, [tag, limit], recent)
            demo.load(backend.recent, [tag, limit], recent)
    return demo
