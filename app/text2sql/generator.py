import re
from dataclasses import dataclass
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)

def _strip_thinking(text: str) -> str:
    return re.sub(_THINK_BLOCK_RE, "", text).strip()

def extract_sql(text: str) -> str:
    """
    Extract SQL from raw model output.
    Handles:
      - optional <think> blocks
      - code fences ```sql ... ```
      - plain SQL
    """
    text = _strip_thinking(text).strip()

    fence = re.search(r"```sql\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip().rstrip(";") + ";"

    fence2 = re.search(r"```\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fence2:
        candidate = fence2.group(1).strip()
        if candidate.lower().startswith(("select", "with")):
            return candidate.rstrip(";") + ";"

    m = re.search(r"(?is)\b(select|with)\b.*", text)
    if m:
        sql = m.group(0).strip()
        sql = sql.rstrip(";") + ";"
        return sql

    return text.rstrip(";") + ";"

def generate_sql_with_constraints(
    gen,
    messages: list[dict],
    required_substrings: list[str] | None = None,
    required_regex: list[str] | None = None,
    max_attempts: int = 3,
) -> str:
    """
    Generates SQL and retries if required tokens/patterns are missing.
    This helps small models reliably include required output columns and correct formulas.
    """
    required_substrings = required_substrings or []
    required_regex = required_regex or []

    current_messages = list(messages)
    last_sql = ""

    for _ in range(max_attempts):
        sql = gen.generate_sql(current_messages)
        last_sql = sql

        low = sql.lower()

        missing_sub = [s for s in required_substrings if s.lower() not in low]
        missing_re = [pat for pat in required_regex if re.search(pat, sql, flags=re.IGNORECASE | re.DOTALL) is None]

        if not missing_sub and not missing_re:
            return sql

        feedback_parts = []
        if missing_sub:
            feedback_parts.append(f"Missing required SQL parts: {', '.join(missing_sub)}.")
        if missing_re:
            feedback_parts.append("Your SQL does not match required patterns. Rewrite accordingly.")
        feedback_parts.append("Rewrite the SQL. Output only one SQL statement, no markdown, no explanation.")

        current_messages = current_messages + [
            {"role": "user", "content": " ".join(feedback_parts)}
        ]

    return last_sql

@dataclass
class Qwen3Text2SQLGenerator:
    model_name: str = "Qwen/Qwen3-0.6B"
    device_map: str = "auto"
    max_new_tokens: int = 256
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
        """
        Generates raw model text.
        """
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

    def generate_sql(self, messages: List[dict]) -> str:
        raw = self.generate(messages)
        return extract_sql(raw)