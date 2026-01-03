from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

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

@app.post('/classify', response_model=Result)
def classify(email: Email):
    # Preprocess normalised emails
    text = f"{email.subject or ''} {email.text or ''}".lower()
    messageId = email.messageId

    # LLM Encoder

    # Pooled Representation

    # Fine Tune on Labelled Emails

    # Run emails through classifier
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
        messageId=messageId,
        category=category,
        urgency=urgency,
        confidence=confidence,
        reason=reason,
    )