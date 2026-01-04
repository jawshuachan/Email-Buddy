import json
import os
import logging
import re
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel
import tiktoken
import torch

from model import GPTModel, generate, text_to_token_ids, token_ids_to_text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s"
)
logger = logging.getLogger("emailbuddy")

app = FastAPI()

class Email(BaseModel):
    messageId: Optional[str] = None
    fromEmail: Optional[str] = None
    subject: Optional[str] = None
    text: Optional[str] = None

class Result(BaseModel):
    messageId: str
    category: str
    urgency: str
    confidence: float
    reason: str

MODEL_WEIGHTS_PATH = os.getenv("SFT_WEIGHTS_PATH", "gpt2-medium355M-sft-standalone.pth")

BASE_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "drop_rate": 0.0,
    "qkv_bias": True,
    "emb_dim": 1024,
    "n_layers": 24,
    "n_heads": 16,
}

_tokenizer = None
_device = None
_model = None


def _format_prompt(subject: Optional[str], body: Optional[str]) -> str:
    instruction_text = (
        "You are an email triage assistant. "
        "Return ONLY a single JSON object, with no extra text, no markdown."
        "Schema: {\"category\":\"admin|work|other\",\"urgency\":\"low|medium|high\",\"confidence\":0.0,\"reason\":\"string\"}"
    )
    input_text = f"Subject: {subject or ''}\nBody: {body or ''}"
    return (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{instruction_text}"
        f"\n\n### Input:\n{input_text}"
        "\n\n### Response:\n"
    )


def _extract_json(text: str) -> dict:
    text = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "").strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON braces found. Text: {text[:200]!r}")

    candidate = text[start:end + 1].strip()
    return json.loads(candidate)


@app.on_event("startup")
def load_model():
    global _tokenizer, _device, _model
    _tokenizer = tiktoken.get_encoding("gpt2")
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(MODEL_WEIGHTS_PATH):
        raise FileNotFoundError(
            f"Model weights not found: {MODEL_WEIGHTS_PATH}. "
            "Set SFT_WEIGHTS_PATH or place the weights at this path."
        )

    _model = GPTModel(BASE_CONFIG)
    state_dict = torch.load(MODEL_WEIGHTS_PATH, map_location=_device)
    _model.load_state_dict(state_dict)
    _model.to(_device)
    _model.eval()


@app.post('/classify', response_model=Result)
def classify(email: Email):
    # Preprocess normalised emails
    text = f"{email.subject or ''} {email.text or ''}".lower()
    messageId = email.messageId
    prompt = _format_prompt(email.subject, email.text)

    with torch.no_grad():
        token_ids = generate(
            model=_model,
            idx=text_to_token_ids(prompt, _tokenizer).to(_device),
            max_new_tokens=128,
            context_size=BASE_CONFIG["context_length"],
        )
    generated_text = token_ids_to_text(token_ids, _tokenizer)
    response_text = generated_text[len(prompt):].strip()

    try:
        parsed = _extract_json(response_text)
        category = parsed.get("category", "other")
        urgency = parsed.get("urgency", "low")
        confidence = float(parsed.get("confidence", 0.5))
        reason = parsed.get("reason", "no reason provided")
        messageId = messageId or parsed.get("messageId")
    except Exception as e:
        logger.exception("Parse failed, falling back. Error=%s", e)
        if any(k in text for k in ["invoice", "payment", "bill"]):
            category = "admin"
            urgency = "medium"
            confidence = 0.75
            reason = "matched keywords: invoice/payment"
        elif any(k in text for k in ["urgent", "asap", "deadline", "today"]):
            category = "work"
            urgency = "high"
            confidence = 0.85
            reason = "matched urgency keywords"
        else:
            category = "other"
            urgency = "low"
            confidence = 0.50
            reason = "no strong signals detected"

    # Return result object
    return Result(
        messageId=messageId or "",
        category=category,
        urgency=urgency,
        confidence=confidence,
        reason=reason,
    )
