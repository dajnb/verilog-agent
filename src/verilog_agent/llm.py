import json
import os

from dotenv import dotenv_values
from openai import OpenAI, OpenAIError
from pydantic import ValidationError

from .generation import DesignPlan, Generated
from .models import Candidate, Patch, Spec
from .semantic_ir import Corrections, SemanticIR, extract
from .semantic_ir.plan import Inventory, Projection, plan, resolve
from .semantic_ir.review import Review
from .verification import Trace
from .verification_planner import IndependentReview, Suite


class LanguageModel:
    """OpenAI-compatible chat endpoint with JSON schema-constrained responses."""

    def __init__(self, requirements=None):
        self.requirements = requirements
        config = {**dotenv_values(".env", interpolate=False), **os.environ}
        key = config.get("LLM_API_KEY")
        if key:
            url = config.get("LLM_BASE_URL")
            self.model = config.get("LLM_MODEL_ID") or "qwen3.7-plus"
            if not url:
                raise ValueError("Set LLM_BASE_URL with LLM_API_KEY")
        else:
            key = config.get("OPENAI_API_KEY")
            if not key:
                raise ValueError("Set LLM_API_KEY or OPENAI_API_KEY before using run")
            url = config.get("OPENAI_BASE_URL")
            self.model = config.get("OPENAI_MODEL", "gpt-4.1-mini")
        timeout = float(config.get("LLM_TIMEOUT", "60"))
        self.client = OpenAI(api_key=key, base_url=url, timeout=timeout, max_retries=1)

    def ask(self, schema, instruction, **inputs):
        request = {"name": schema.__name__, "strict": True, "schema": schema.model_json_schema()}
        try:
            answer = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                extra_body={"enable_thinking": False}
                if self.client.base_url.host.endswith(".aliyuncs.com")
                and self.model.startswith("qwen3")
                else None,
                max_tokens=4096
                if schema
                in (
                    SemanticIR,
                    Corrections,
                    Inventory,
                    Projection,
                    Review,
                    Generated,
                    DesignPlan,
                    Trace,
                    Suite,
                    IndependentReview,
                )
                else 1200,
                messages=[
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
                ],
                response_format={"type": "json_schema", "json_schema": request},
            )
            return schema.model_validate_json(answer.choices[0].message.content or "")
        except (OpenAIError, ValidationError, IndexError) as exc:
            if isinstance(exc, ValidationError) and schema in (SemanticIR, Corrections):
                raise
            # Provider errors can include credentials or request fragments.
            code = getattr(exc, "status_code", None)
            raise RuntimeError(
                f"LLM {schema.__name__}: {type(exc).__name__} {code or ''}"
            ) from None

    def parse(self, task, emit=lambda *args, **kwargs: None):
        if self.requirements is None:
            requirements = resolve(plan(task, self.ask, emit), {})
        else:
            if self.requirements.get("task", "").strip() != task.strip():
                raise ValueError("任务与需求文件不匹配")
            answers = {
                k: v["value"]
                for k, v in self.requirements["decisions"].items()
                if v["source"] == "answer"
            }
            requirements = resolve(self.requirements, answers)
        emit("requirements", document=requirements)
        if requirements["warnings"]:
            emit("requirement_warnings", count=len(requirements["warnings"]), file="requirements.json")
        if requirements["status"] == "incomplete":
            raise ValueError(" | ".join(requirements["blockers"]) + ", inspect requirements.json")
        spec = Spec.from_ir(extract(task, self.ask, emit))
        return spec.model_copy(update={"requirements": requirements})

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
            "Repair the smallest faulty RTL fragment indicated by the diagnostic. "
            "Copy a unique fragment verbatim into old. Put its synthesizable replacement in new. "
            "Preserve correct behavior and meet the exact user interface. Use hints only if "
            "relevant. Avoid failed attempts. Do not change the tests, emit logs or hardcode vectors.",
            task=task,
            spec=spec.model_dump(),
            diagnostic=diagnostic.model_dump(),
            source=source,
            reference_fix=hints,
        )
