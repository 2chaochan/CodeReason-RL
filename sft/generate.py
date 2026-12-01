"""Reload a saved adapter and generate text only; never execute generated code."""
import argparse
from pathlib import Path
from data_utils import prompt_for


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--instruction", default="Write a Python function add_numbers(a, b) that returns their sum.")
    p.add_argument("--input", default="")
    p.add_argument("--output", default="generation.txt")
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True,
        quantization_config=quant, device_map={"": 0}, torch_dtype=torch.float16, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, args.adapter, local_files_only=True).eval()
    inputs = tokenizer(prompt_for({"instruction": args.instruction, "input": args.input}),
                       add_special_tokens=False, return_tensors="pt").to("cuda:0")
    with torch.inference_mode():
        result = model.generate(**inputs, max_new_tokens=512, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(result[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
