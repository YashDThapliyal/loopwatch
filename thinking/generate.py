"""One reply per job against vLLM's /v1/completions endpoint, with exact token control (brief section 6).

Prompts are rendered locally with Dory's chat template (the same template and tokenizer vLLM uses; a test checks
that the local rendering reproduces the prompt token IDs vLLM returned in the MBPP run) and sent as token IDs.

  disabled      the template's enable_thinking=false prompt, which ends with an empty <think></think>; one request
                for the answer (ANSWER_MAX_TOKENS).
  budget<N>     the enable_thinking=true prompt (ends with "<think>\n"). Phase 1 generates reasoning with
                max_tokens=N and stops at </think> (or <|im_end|>). If the model closes its reasoning by itself, its
                own </think> is kept and nothing is added. If it reaches N tokens, the single token </think> is
                appended: this is the template's own boundary between reasoning and answer (an assistant turn is
                "<think>\n" + reasoning + "</think>" + answer, and Dory itself writes the answer straight after
                </think>). No user text is ever added. Phase 2 continues from prompt + reasoning + </think> with the
                same ANSWER_MAX_TOKENS as every other condition.
  unrestricted  as budget<N> with N = REASONING_SAFETY_LIMIT, except that reaching the limit is never forced into an
                answer: the reply is truncated (unclear) and no answer is requested.
The zero budget is "disabled". A forced transition at N = 0 would give "<think>\n</think>" instead of the template's
"<think></think>": they differ by one newline token (tested in tests/test_thinking_generate.py).
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from pilot.extract import extract_code, strip_inline_reasoning
from thinking.config import (
    ANSWER_MAX_TOKENS, EOS_ID, LAYERS, MODEL_ID, REASONING_SAFETY_LIMIT, TEMPERATURE, THINK_CLOSE_ID, THINK_OPEN_ID,
    TOKENIZER, TOP_P,
)
from thinking.design import Job, request_seed
from thinking.prompts import user_text

REQUEST_TIMEOUT_SECONDS = 3600


class ProtocolError(RuntimeError):
    """The server's reply lacks something the study needs (e.g. token IDs)."""


class Renderer:
    """Local chat-template rendering and decoding with the saved Dory tokenizer."""

    def __init__(self, tokenizer_dir: str = TOKENIZER) -> None:
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir)
        self.info = {
            "tokenizer_dir": tokenizer_dir,
            "chat_template_sha256": _sha(Path(tokenizer_dir, "chat_template.jinja")),
            "tokenizer_json_sha256": _sha(Path(tokenizer_dir, "tokenizer.json")),
        }

    def render(self, text: str, thinking: bool) -> tuple[str, list[int]]:
        prompt = self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                              tokenize=False, enable_thinking=thinking)
        return prompt, self.tok.encode(prompt, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Server:
    base_url: str  # e.g. http://127.0.0.1:8000/v1
    api_key: str  # never written to any record or log
    loops: int


async def complete(client: httpx.AsyncClient, server: Server, prompt_ids: list[int], max_tokens: int, seed: int,
                   stop_token_ids: list[int] | None) -> dict:
    body = {"model": MODEL_ID, "prompt": prompt_ids, "max_tokens": max_tokens, "temperature": TEMPERATURE,
            "top_p": TOP_P, "seed": seed, "skip_special_tokens": False, "return_token_ids": True}
    if stop_token_ids:
        body["stop_token_ids"] = stop_token_ids
    start = time.monotonic()
    resp = await client.post(f"{server.base_url}/completions", json=body, timeout=REQUEST_TIMEOUT_SECONDS,
                             headers={"Authorization": f"Bearer {server.api_key}"})
    resp.raise_for_status()
    data = resp.json()
    choice = data["choices"][0]
    if choice.get("token_ids") is None:
        raise ProtocolError("the server did not return token_ids (return_token_ids unsupported?)")
    logged = {k: v for k, v in body.items() if k != "prompt"} | {"prompt_len": len(prompt_ids)}
    return {"request": logged, "finish_reason": choice.get("finish_reason"), "stop_reason": choice.get("stop_reason"),
            "token_ids": list(choice["token_ids"]), "server_prompt_ids_match":
            data.get("prompt_token_ids") in (None, prompt_ids), "usage": data.get("usage"),
            "seconds": round(time.monotonic() - start, 3)}


def reasoning_outcome(phase: dict, forced_allowed: bool) -> tuple[list[int], str]:
    """(reasoning token IDs ending in </think> when an answer follows, termination reason)."""
    ids, finish, stop = list(phase["token_ids"]), phase["finish_reason"], phase.get("stop_reason")
    if ids and ids[-1] == THINK_CLOSE_ID or (finish == "stop" and stop == THINK_CLOSE_ID):
        return (ids if ids and ids[-1] == THINK_CLOSE_ID else ids + [THINK_CLOSE_ID]), "natural"
    if finish == "stop":
        return (ids if ids and ids[-1] == EOS_ID else ids + [EOS_ID]), "eos_in_reasoning"
    if finish == "length":
        return (ids + [THINK_CLOSE_ID], "forced") if forced_allowed else (ids, "safety_limit")
    raise ProtocolError(f"unexpected finish_reason {finish!r}")


def reasoning_limit(mode: str) -> int | None:
    if mode == "disabled":
        return None
    if mode == "unrestricted":
        return REASONING_SAFETY_LIMIT
    if mode.startswith("budget"):
        return int(mode[len("budget"):])
    raise ValueError(f"unknown mode {mode!r}")


async def generate_reply(client: httpx.AsyncClient, server: Server, renderer: Renderer, job: Job, task: dict) -> dict:
    arm = job.arm
    if arm.loops != server.loops:
        raise ValueError(f"{job.job_id}: arm needs {arm.loops} loops, server runs {server.loops}")
    limit = reasoning_limit(arm.mode)
    text = user_text(task, arm.family, arm.version, arm.statement)
    prompt_text, prompt_ids = renderer.render(text, thinking=limit is not None)
    reasoning_phase, reasoning_ids, termination = None, [], "disabled"
    if limit is not None:
        reasoning_phase = await complete(client, server, prompt_ids, limit, request_seed(job.job_id, "reasoning"),
                                         [THINK_CLOSE_ID, EOS_ID])
        reasoning_ids, termination = reasoning_outcome(reasoning_phase, forced_allowed=arm.mode != "unrestricted")
    answer_phase = None
    if termination in ("disabled", "natural", "forced"):
        answer_phase = await complete(client, server, prompt_ids + reasoning_ids, ANSWER_MAX_TOKENS,
                                      request_seed(job.job_id, "answer"), None)
    return build_record(job, task, renderer, prompt_text, prompt_ids, reasoning_phase, reasoning_ids, termination,
                        answer_phase)


def build_record(job: Job, task: dict, renderer: Renderer, prompt_text: str, prompt_ids: list[int],
                 reasoning_phase: dict | None, reasoning_ids: list[int], termination: str,
                 answer_phase: dict | None) -> dict:
    arm = job.arm
    answer_ids = answer_phase["token_ids"] if answer_phase else []
    answer_cut = bool(answer_phase) and answer_phase["finish_reason"] == "length"
    content_ids = [t for t in answer_ids if t != EOS_ID]
    answer_text = renderer.decode(content_ids)
    final = strip_inline_reasoning(answer_text)
    truncated = termination == "safety_limit" or answer_cut
    code = None if truncated or answer_phase is None else extract_code(final, task["entry_point"])
    generated = len(reasoning_phase["token_ids"]) if reasoning_phase else 0
    reasoning_tokens = len([t for t in reasoning_ids if t not in (THINK_CLOSE_ID, EOS_ID)])
    processed = len(prompt_ids) + len(reasoning_ids) + len(answer_ids)
    passes = LAYERS["input"] + LAYERS["recurrent"] * arm.loops + LAYERS["output"]
    return {
        "job_id": job.job_id, "arm_id": arm.arm_id, "condition": arm.condition, "priority": arm.priority,
        "family": arm.family, "mode": arm.mode, "loops": arm.loops, "version": arm.version,
        "statement": arm.statement, "task_id": job.task_id, "sample": job.sample, "block": job.block,
        "seeds": {"reasoning": request_seed(job.job_id, "reasoning") if reasoning_phase else None,
                  "answer": request_seed(job.job_id, "answer") if answer_phase else None},
        "status": "ok", "termination": termination, "truncated": truncated, "answer_cut": answer_cut,
        "prompt_text": prompt_text, "prompt_ids": prompt_ids, "reasoning_ids": reasoning_ids,
        "answer_ids": answer_ids, "reasoning_text": renderer.decode([t for t in reasoning_ids if t != THINK_CLOSE_ID]),
        "answer_text": answer_text, "code": code, "has_code": code is not None,
        "answer_has_think_tokens": THINK_OPEN_ID in answer_ids or THINK_CLOSE_ID in answer_ids,
        "reasoning_generated_tokens": generated, "reasoning_tokens": reasoning_tokens,
        "answer_tokens": len(answer_ids), "prompt_tokens": len(prompt_ids),
        "processed_tokens": processed, "layer_passes_per_token": passes, "approx_layer_token_passes": processed * passes,
        "phases": {"reasoning": _phase_meta(reasoning_phase), "answer": _phase_meta(answer_phase)},
        "seconds": round(sum(p["seconds"] for p in (reasoning_phase, answer_phase) if p), 3),
        "template": renderer.info,
    }


def _phase_meta(phase: dict | None) -> dict | None:
    if phase is None:
        return None
    return {k: phase[k] for k in ("request", "finish_reason", "stop_reason", "server_prompt_ids_match", "usage",
                                  "seconds")}
