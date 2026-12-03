from functools import lru_cache
import os

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@lru_cache(maxsize=1)
def load_model():
    model_id = os.environ["MODEL_REPO_ID"]
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, use_safetensors=True).eval()
    return tokenizer, model


@torch.inference_mode()
def continue_text(prompt, length):
    if not prompt.strip():
        raise gr.Error("Önce bir Türkçe metin yazın.")

    tokenizer, model = load_model()
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    count = inputs.input_ids.shape[-1]
    available = model.config.n_positions - count
    if available < 1:
        raise gr.Error("Metin çok uzun. Lütfen daha kısa bir başlangıç yazın.")
    output = model.generate(
        **inputs, max_new_tokens=min(int(length), available), do_sample=True,
        temperature=0.85, top_k=50, top_p=0.93, repetition_penalty=1.12,
    )
    continuation = tokenizer.decode(output[0, count:], skip_special_tokens=True)
    return continuation if continuation.strip() else "Model bu metni bitirdi. Başka bir başlangıç deneyin."


def build_demo():
    with gr.Blocks(title="Türkçe Metin Tamamlama") as demo:
        gr.Markdown(
            "# Türkçe Metin Tamamlama\n"
            "Bir Türkçe cümle veya paragrafın başlangıcını yazın. "
            "Model metninizi tamamlar; soru yanıtlayan bir sohbet botu değildir."
        )
        prompt = gr.Textbox(label="Başlangıç metni", placeholder="İstanbul'da bir sabah…", lines=3)
        length = gr.Slider(16, 96, value=48, step=8, label="Uzunluk (en fazla token)")
        generate = gr.Button("Devamını yaz", variant="primary")
        output = gr.Textbox(label="Modelin yazdığı devam", lines=6, interactive=False)
        generate.click(continue_text, inputs=[prompt, length], outputs=output)
        gr.Examples(
            examples=[["İstanbul'da bir sabah"], ["Türkiye'nin en güzel kıyılarından biri"]],
            inputs=[prompt], label="Örnek başlangıçlar",
        )
    return demo


if __name__ == "__main__":
    load_model()
    build_demo().launch()
