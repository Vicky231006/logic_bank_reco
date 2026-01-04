from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
from enum import Enum

class Currency(str, Enum):
    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"
    INR = "INR"
    JPY = "JPY"

class Transaction(BaseModel):
    id: str
    amount: float
    currency: Currency
    timestamp: datetime
    description: str
    entity_id: str
    counterparty_id: Optional[str] = None
    reference_id: Optional[str] = None

class ReconciliationRequest(BaseModel):
    transaction1: Transaction = Field(..., alias="tx1")
    transaction2: Transaction = Field(..., alias="tx2")

    class Config:
        populate_by_name = True

class Decision(str, Enum):
    AUTO_RESOLVE = "AUTO_RESOLVE"
    ESCALATE = "ESCALATE"

class AuditStatus(str, Enum):
    PENDING = "PENDING"
    ANCHORED = "ANCHORED"
    FAILED = "FAILED"

class EntityInfo(BaseModel):
    source: str
    counterparty: str

class ReconciliationResponse(BaseModel):
    decision: Decision
    confidence: float = Field(..., ge=0.0, le=1.0)
    explanation: List[str]
    entities: EntityInfo
    audit_status: AuditStatus
    audit_hash: Optional[str] = None
