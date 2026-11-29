

import os, ast, re, torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

GENERAL = "Qwen/Qwen2.5-0.5B-Instruct"
CODER   = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

SYSTEM_PROMPT = (
    "You are a Python coding assistant. Reply with exactly one line of "
    "Python code that answers the request. Do not add explanations or markdown."
)

def build_messages(intent):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": intent},
    ]

def clean_answer(text):
    text = (text or "").strip()
    m = re.search(r"```(?:python|py)?\s*\n?(.*?)```", text, flags=re.S | re.I)
    if m:
        text = m.group(1).strip()
    lines = [l.rstrip() for l in text.splitlines() if l.strip()]
    return lines[0] if lines else ""

def is_valid(code):
    if not code.strip():
        return False
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False

print("⏳ جاري تحميل النماذج والمحولات في الذاكرة (يستغرق لحظات)...")

# 1. تحميل النموذج العام
tok_gen = AutoTokenizer.from_pretrained(GENERAL)
tok_gen.padding_side = "left"
if tok_gen.pad_token_id is None:
    tok_gen.pad_token_id = tok_gen.eos_token_id

model_gen = AutoModelForCausalLM.from_pretrained(GENERAL, dtype=torch.float32)
has_adapter_gen = False
if os.path.isdir("adapter_general"):
    model_gen = PeftModel.from_pretrained(model_gen, "adapter_general")
    has_adapter_gen = True
model_gen.eval()
print("  ✓ النموذج العام جاهز")

# 2. تحميل نموذج الكود
tok_coder = AutoTokenizer.from_pretrained(CODER)
tok_coder.padding_side = "left"
if tok_coder.pad_token_id is None:
    tok_coder.pad_token_id = tok_coder.eos_token_id

model_coder = AutoModelForCausalLM.from_pretrained(CODER, dtype=torch.float32)
has_adapter_coder = False
if os.path.isdir("adapter_coder"):
    model_coder = PeftModel.from_pretrained(model_coder, "adapter_coder")
    has_adapter_coder = True
model_coder.eval()
print("  ✓ نموذج الكود جاهز")

def generate_one(tok, model, question, use_adapter=True):
    prompt = tok.apply_chat_template(
        build_messages(question), tokenize=False, add_generation_prompt=True
    )
    enc = tok(prompt, return_tensors="pt")
    
    with torch.no_grad():
        if isinstance(model, PeftModel) and not use_adapter:
            with model.disable_adapter():
                out = model.generate(
                    **enc, max_new_tokens=128, do_sample=False, pad_token_id=tok.pad_token_id
                )
        else:
            out = model.generate(
                **enc, max_new_tokens=128, do_sample=False, pad_token_id=tok.pad_token_id
            )
            
    new = out[:, enc["input_ids"].shape[1]:]
    raw = tok.decode(new[0], skip_special_tokens=True)
    return clean_answer(raw)

def predict(question):
    if not question.strip():
        empty_ans = ["", "", "", ""]
        empty_val = ["⚠️ أدخل سؤالاً أولاً"] * 4
        return empty_ans + empty_val

    # 1. General Base
    ans_m1 = generate_one(tok_gen, model_gen, question, use_adapter=False)
    # 2. General Fine-tuned
    ans_m3 = generate_one(tok_gen, model_gen, question, use_adapter=has_adapter_gen)
    # 3. Coder Base
    ans_m2 = generate_one(tok_coder, model_coder, question, use_adapter=False)
    # 4. Coder Fine-tuned
    ans_m4 = generate_one(tok_coder, model_coder, question, use_adapter=has_adapter_coder)

    answers = [ans_m1, ans_m3, ans_m2, ans_m4]
    validity = [
        "✅ Valid Python" if is_valid(a) else "❌ Invalid Python"
        for a in answers
    ]
    return answers + validity

# بناء واجهة Gradio
custom_theme = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate"
)

with gr.Blocks(title="Python Coding Assistant – CSC 1401", theme=custom_theme) as demo:
    gr.Markdown(
        """
        # 🐍 Python Coding Assistant
        ### CSC 1401: Artificial Intelligence – Project (30%)
        **حول الطلب باللغة الإنجليزية إلى سطر كود بايثون مع مقارنة النماذج الأربعة جنباً إلى جنب.**
        """
    )
    with gr.Row():
        q_box = gr.Textbox(
            label="💬 اكتب طلب الكود بالإنجليزية (Coding Request)",
            placeholder="مثال: How do you divide each element in a list by an int?",
            lines=2,
            scale=5
        )
        btn = gr.Button("توليد الكود ▶", variant="primary", scale=1)

    gr.Markdown("---")
    gr.Markdown("### 📊 مقارنة النماذج الأربعة (Model Comparison)")

    labels = [
        ("M1: Qwen2.5-0.5B-Instruct (General Base)", "general_base"),
        ("M3: Qwen2.5-0.5B + LoRA (General Fine-tuned)", "general_ft"),
        ("M2: Qwen2.5-Coder-0.5B-Instruct (Coder Base)", "coder_base"),
        ("M4: Qwen2.5-Coder-0.5B + LoRA (Coder Fine-tuned)", "coder_ft"),
    ]

    ans_outputs = []
    val_outputs = []

    with gr.Row():
        for title, tag in labels:
            with gr.Column():
                gr.Markdown(f"#### {title}")
                a = gr.Textbox(label="الكود المولد (Generated Code)", lines=3, interactive=False)
                v = gr.Textbox(label="صحة الكود (Syntax Validity)", lines=1, interactive=False)
                ans_outputs.append(a)
                val_outputs.append(v)

    all_outputs = ans_outputs + val_outputs

    gr.Markdown("---")
    gr.Examples(
        examples=[
            ["How do you divide each element in a list by an int?"],
            ["Sort a list of dictionaries by the key 'age'."],
            ["Get the index of the maximum value in a list."],
            ["Flatten a list of lists into one list."],
            ["Count the frequency of each word in a string."],
            ["check if all elements in a list are identical"],
        ],
        inputs=[q_box],
        label="📌 أمثلة جاهزة للاختبار (Click any example to test)"
    )

    btn.click(fn=predict, inputs=[q_box], outputs=all_outputs)
    q_box.submit(fn=predict, inputs=[q_box], outputs=all_outputs)

if __name__ == "__main__":
    print("\n🚀 تشغيل خادم Gradio على المنفذ 7860...")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
