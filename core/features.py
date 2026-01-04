import jellyfish
from typing import Dict, Any
from reconciliation_engine.core.types import Transaction

def extract_features(tx1: Transaction, tx2: Transaction) -> Dict[str, float]:
    """
    Extracts normalized features for reconciliation.
    
    Features:
    - amt_abs_diff: Absolute difference in amount.
    - amt_relative_diff: Relative difference (0.0 if exact match).
    - time_diff_sec: Absolute time difference in seconds.
    - desc_similarity: Jaro-Winkler similarity of descriptions (0.0-1.0).
    - same_entity: 1.0 if same entity, 0.0 otherwise.
    - currency_match: 1.0 if same currency, 0.0 otherwise.
    """
    
    # 1. Amount Features
    amt_abs_diff = abs(tx1.amount - tx2.amount)
    
    # Avoid division by zero
    max_amt = max(abs(tx1.amount), abs(tx2.amount), 1e-9)
    amt_relative_diff = amt_abs_diff / max_amt
    
    # 2. Time Features
    time_diff = abs((tx1.timestamp - tx2.timestamp).total_seconds())
    
    # 3. Text Features (Description & Reference)
    # We combine description and reference for a holistic text similarity score
    # or we can keep them separate. The plan specified desc_similarity.
    # Let's normalize strings first (lowercase)
    s1 = (tx1.description or "").lower()
    s2 = (tx2.description or "").lower()
    desc_sim = jellyfish.jaro_winkler_similarity(s1, s2)
    
    # Reference similarity (if available)
    r1 = (tx1.reference_id or "").lower()
    r2 = (tx2.reference_id or "").lower()
    ref_sim = 0.0
    if r1 and r2:
        ref_sim = jellyfish.jaro_winkler_similarity(r1, r2)
    elif not r1 and not r2:
        ref_sim = 1.0 # Both missing is a "match" in structure
    
    # 4. Categorical Features
    same_entity = 1.0 if tx1.entity_id == tx2.entity_id else 0.0
    currency_match = 1.0 if tx1.currency == tx2.currency else 0.0
    
    return {
        "amt_abs_diff": float(amt_abs_diff),
        "amt_relative_diff": float(amt_relative_diff),
        "time_diff_sec": float(time_diff),
        "desc_similarity": float(desc_sim),
        "ref_similarity": float(ref_sim), # Added as it's useful
        "same_entity": float(same_entity),
        "currency_match": float(currency_match)
    }
