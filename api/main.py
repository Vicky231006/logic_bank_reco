from fastapi import FastAPI, BackgroundTasks, HTTPException
from contextlib import asynccontextmanager
from reconciliation_engine.core.types import (
    ReconciliationRequest, 
    ReconciliationResponse, 
    EntityInfo, 
    AuditStatus
)
from reconciliation_engine.core.ml import ReconciliationEngine
from reconciliation_engine.audit.anchor import anchor_result
import asyncio

# Global ML Engine Instance
ml_engine = ReconciliationEngine()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model on startup
    # In production, we might want to fail if model is missing, 
    # but here we'll try to train if missing for convenience of the demo
    try:
        ml_engine.load_model()
    except:
        print("Model not found. Training a fresh model...")
        ml_engine.train()
    yield
    # Cleanup if needed

app = FastAPI(title="Reconciliation Engine API", lifespan=lifespan)

@app.post("/reconcile", response_model=ReconciliationResponse)
async def reconcile_transactions(
    request: ReconciliationRequest, 
    background_tasks: BackgroundTasks
):
    """
    Reconciles two transactions and returns a decision.
    Triggers an async blockchain audit anchor in the background.
    """
    tx1 = request.transaction1
    tx2 = request.transaction2
    
    # 1. ML Inference
    try:
        decision, confidence, explanation = ml_engine.predict(tx1, tx2)
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    # 2. Prepare Audit Data
    # We assume tx1 is "source" and tx2 is "counterparty" for the response structure,
    # though in reconciliation they are symmetric.
    entities_info = EntityInfo(
        source=tx1.entity_id,
        counterparty=tx2.entity_id
    )
    
    tx_ids = [tx1.id, tx2.id]
    entities_list = [tx1.entity_id, tx2.entity_id]
    
    # 3. Trigger Background Audit (Fire and Forget)
    # We return "PENDING" status because the actual blockchain write happens in background.
    # The 'audit_hash' field will be None or a placeholder until verified.
    # However, to satisfy the previous implementation's behavior of returning a hash:
    # We will generate the deterministic hash here for reference.
    
    # For this fix, we strictly follow the "Async" pattern.
    # We won't await the anchor. We'll add it to background tasks.
    background_tasks.add_task(anchor_result, decision.value, confidence, tx_ids, entities_list)
    
    return ReconciliationResponse(
        decision=decision,
        confidence=confidence,
        explanation=explanation,
        entities=entities_info,
        audit_status=AuditStatus.PENDING,
        audit_hash=None # Client can query later if we implemented a status endpoint
    )

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": ml_engine.model is not None}
