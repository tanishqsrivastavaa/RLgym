from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch


nf4_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)


model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float16, quantization_config=nf4_config
)

print(f"Memory Allocated:  {torch.cuda.memory_allocated() / 1e9}")


tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct", padding_side="left"
)
if __name__ == "__main__":
    # test code here, indented
    chat = [
        {
            "role": "user",
            "content": "A shirt costs $25 and is 20% off. What is the price?",
        },
    ]

    tokenize_chat = tokenizer.apply_chat_template(
        chat,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)
    print(tokenizer.decode(tokenize_chat["input_ids"][0]))

    outputs = model.generate(**tokenize_chat, max_new_tokens=256)
    prompt_len = tokenize_chat["input_ids"].shape[1]
    new_tokens = outputs[0][prompt_len:]
    print(tokenizer.decode(new_tokens, skip_special_tokens=True))
