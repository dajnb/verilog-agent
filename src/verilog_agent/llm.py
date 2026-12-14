import json
import os

from openai import OpenAI, OpenAIError
from pydantic import ValidationError

from .models import Candidate, Patch, Spec


class LanguageModel:
    """OpenAI-compatible chat endpoint with JSON schema-constrained responses."""

    def __init__(self):
        self.model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("Set OPENAI_API_KEY before using run")
        self.client = OpenAI(timeout=120, max_retries=1)

    def ask(self, schema, instruction, **inputs):
        request = {"name": schema.__name__, "strict": True, "schema": schema.model_json_schema()}
        try:
            answer = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                max_tokens=1200,
                messages=[
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
                ],
                response_format={"type": "json_schema", "json_schema": request},
            )
            return schema.model_validate_json(answer.choices[0].message.content or "")
        except (OpenAIError, ValidationError, IndexError) as exc:
            # Provider errors can include credentials or request fragments.
            code = getattr(exc, "status_code", None)
            raise RuntimeError(
                f"LLM {schema.__name__}: {type(exc).__name__} {code or ''}"
            ) from None

    def parse(self, task):
        return self.ask(
            Spec,
            "Extract the RTL specification. Use unknown or ambiguous for missing "
            "or conflicting fields. Timing is combinational or sequential if known. "
            "Signedness refers to the intended arithmetic.",
            task=task,
        )

    def generate(self, task, spec, hints):
        result = self.ask(
            Candidate,
            "Write one complete synthesizable Verilog module matching the "
            "exact interface. Use plain Verilog without markdown, directives, initial "
            "blocks, or testbenches. Apply the matching Verilog example in hints if relevant.",
            task=task,
            spec=spec.model_dump(),
            hints=hints,
        )
        return result.rtl

    def repair(self, task, spec, hints, source, diagnostic):
        return self.ask(
            Patch,
            "You are a Verilog engineer. Replace the buggy assignment using the reference fix. "
            "Copy the original assignment verbatim into old. In new, use the reference expression "
            "adapted to the actual signals. Keep the interface unchanged. Never copy the bug into new.",
            task=task,
            spec=spec.model_dump(),
            diagnostic=diagnostic.model_dump(),
            source=source,
            reference_fix=hints,
        )
