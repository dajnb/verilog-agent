import json
import os

from dotenv import dotenv_values
from openai import OpenAI, OpenAIError
from pydantic import ValidationError

from .cycle_model import Equations, Logic
from .generation import DesignPlan, Generated
from .models import Candidate, Patch, Recovery, Spec
from .plan_repair import validate_plan
from .prompts import CYCLE_SHAPE
from .prompts import render as prompt_for
from .semantic_ir import Corrections, SemanticIR, resolve
from .semantic_ir.compact import TaskSpec, compact
from .semantic_ir.plan import Inventory, Projection
from .semantic_ir.review import Review
from .semantic_ir.source import Alignment, compare, source_document
from .verification import Trace
from .verification_planner import (
    CycleAudit,
    CycleSuite,
    IndependentReview,
    LogicSuite,
    Suite,
)


class LanguageModel:
    """OpenAI-compatible client. Validate every response locally with Pydantic."""

    def __init__(self, requirements=None, *, timing_defaults=True):
        self.lightweight = timing_defaults
        self.timing_defaults = timing_defaults
        self.requirements = requirements
        config = {**dotenv_values(".env", interpolate=False), **os.environ}
        key = config.get("LLM_API_KEY")
        if key:
            url = config.get("LLM_BASE_URL") or "https://api.deepseek.com"
            self.model = config.get("LLM_MODEL_ID") or "deepseek-flash"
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
        response_format = {"type": "json_schema", "json_schema": request}
        extra = None
        host = self.client.base_url.host
        if host == "api.deepseek.com":
            # The official API exposes JSON mode. Supply the schema in the prompt.
            response_format = {"type": "json_object"}
            instruction += (
                CYCLE_SHAPE
                if self.lightweight and schema is CycleSuite
                else (
                    "\nReturn exactly one JSON object matching this schema, without fences:\n"
                    + json.dumps(request["schema"], ensure_ascii=False, separators=(",", ":"))
                )
            )
            extra = {"thinking": {"type": "disabled"}}
        elif host.endswith(".aliyuncs.com") and self.model.startswith("qwen3"):
            extra = {"enable_thinking": False}
        try:
            client = self.client.with_options(max_retries=0) if schema is Recovery else self.client
            answer = client.chat.completions.create(
                model=self.model,
                temperature=0,
                extra_body=extra,
                max_tokens=4096
                if schema
                in (
                    SemanticIR,
                    TaskSpec,
                    Alignment,
                    Corrections,
                    Inventory,
                    Projection,
                    Review,
                    Generated,
                    DesignPlan,
                    Trace,
                    Suite,
                    LogicSuite,
                    Logic,
                    Equations,
                    IndependentReview,
                    CycleAudit,
                    CycleSuite,
                )
                else (300 if schema is Recovery else 1200),
                messages=[
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
                ],
                response_format=response_format,
            )
            if answer.choices[0].finish_reason == "length":
                raise RuntimeError(f"LLM {schema.__name__}: truncated output")
            text = answer.choices[0].message.content or ""
            if self.lightweight and schema in (CycleSuite, Logic):
                return validate_plan(schema, text)
            return schema.model_validate_json(text)
        except (OpenAIError, ValidationError, IndexError) as exc:
            if isinstance(exc, ValidationError) and schema in (SemanticIR, Corrections):
                raise
            # Provider errors can include credentials or request fragments.
            code = getattr(exc, "status_code", None)
            raise RuntimeError(
                f"LLM {schema.__name__}: {type(exc).__name__} {code or ''}"
            ) from None

    def review_rule(self, *, clocked, **context):
        schema, stage = (Equations, "ReviewClock") if clocked else (Logic, "ReviewLogic")
        return self.ask(schema, prompt_for(stage), **context)

    def parse(self, task, emit=lambda *args, **kwargs: None):
        document = source_document(task, self.requirements)
        emit("requirements", document=document)
        facts = task
        if document["decisions"]:
            facts += "\nUser clarifications: " + json.dumps(
                document["decisions"], ensure_ascii=False
            )
        count = document.get("clock_domains", {}).get("clock_count", {}).get("value", 1)
        if getattr(self, "lightweight", False):
            ir, defaults = compact(facts, self.ask, emit, single_clock=str(count) == "1")
            return Spec.from_ir(ir).model_copy(
                update={"requirements": document, "timing_defaults": defaults, "lightweight": True}
            )
        ir, defaults = resolve(
            facts,
            self.ask,
            emit,
            allow_defaults=self.timing_defaults,
            single_clock=str(count) == "1",
        )
        return Spec.from_ir(ir).model_copy(
            update={"requirements": document, "timing_defaults": defaults}
        )

    def align(self, task, spec, source):
        return compare(self.ask, task, spec.requirements, source, self.requirements)

    def generate(self, task, spec, hints):
        result = self.ask(
            Candidate,
            prompt_for("Candidate"),
            task=task,
            interface=spec.interface(),
            answers=spec.answers(),
            hints=hints,
        )
        return result.rtl

    def supervise(self, **snapshot):
        return self.ask(Recovery, prompt_for("Recovery"), **snapshot)

    def repair(self, task, spec, hints, source, diagnostic):
        return self.ask(
            Patch,
            prompt_for("Patch"),
            task=task,
            interface=spec.interface(),
            answers=spec.answers(),
            diagnostic=diagnostic.model_dump(),
            source=source,
            reference_fix=hints,
        )
