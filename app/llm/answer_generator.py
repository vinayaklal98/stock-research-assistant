from dataclasses import dataclass
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

@dataclass
class Qwen3ChatGenerator:
    model_name: str = "Qwen/Qwen3-0.6B"
    device_map: str = "auto"
    max_new_tokens: int = 512
    enable_thinking: bool = False

    def __post_init__(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype="auto",
            device_map=self.device_map,
        )
        self.model.eval()

    @torch.inference_mode()
    def generate(self, messages: List[dict]) -> str:
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        generated = self.model.generate(
            **model_inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )

        output_ids = generated[0][len(model_inputs.input_ids[0]):]
        out = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        return out.strip()

_generator_cache: dict[str, Qwen3ChatGenerator] = {}

def generate_final_answer(messages: list[dict], model_name: str = "Qwen/Qwen3-0.6B") -> str:
    gen = _generator_cache.get(model_name)
    if gen is None:
        gen = Qwen3ChatGenerator(model_name=model_name, max_new_tokens=512, enable_thinking=False)
        _generator_cache[model_name] = gen
    return gen.generate(messages)