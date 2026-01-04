import hashlib
import json
import asyncio
from datetime import datetime
from typing import List, Dict, Any

async def anchor_result(
    decision: str,
    confidence: float,
    tx_ids: List[str],
    entities: List[str]
) -> str:
    """
    Anchors the reconciliation result to a simulated blockchain/ledger.
    This is an ASYNC operation that does not block the main API response.
    
    Returns a mock transaction hash.
    """
    
    # 1. Construct the payload to be hashed
    # Sort tx_ids to ensure deterministic hashing regardless of order
    payload = {
        "timestamp": datetime.utcnow().isoformat(),
        "decision": decision,
        "confidence": confidence,
        "tx_ids": sorted(tx_ids),
        "entities": sorted(entities),
        "batch_id": "BATCH_" + datetime.utcnow().strftime("%Y%m%d")
    }
    
    # 2. Create the hash (SHA-256)
    payload_str = json.dumps(payload, sort_keys=True)
    audit_hash = hashlib.sha256(payload_str.encode()).hexdigest()
    
    # 3. Simulate Ledger Write (Network Latency)
    # In a real system, this would await web3.eth.sendTransaction(...)
    await asyncio.sleep(0.1) 
    
    # 4. Return the "Transaction Hash" of the anchor
    # We prefix with 0x to look like an ETH hash
    mock_tx_hash = "0x" + hashlib.sha256((audit_hash + "salt").encode()).hexdigest()
    
    # Log for demonstration
    print(f"[AUDIT LAYER] Anchored Result: {audit_hash} -> Tx: {mock_tx_hash}")
    
    return mock_tx_hash
