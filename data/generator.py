import random
import uuid
from datetime import datetime, timedelta
from typing import List, Tuple
import pandas as pd
import numpy as np
from reconciliation_engine.core.types import Transaction, Currency

class DataGenerator:
    def __init__(self):
        self.currencies = [c.value for c in Currency]
        self.entities = ["BANK_A", "BANK_B", "CORP_X", "CORP_Y"]
        self.descriptions = [
            "Invoice Payment", "Salary Transfer", "Vendor Settlement",
            "Subscription Fee", "Refund", "Tax Payment", "Dividend Payout"
        ]

    def _generate_base_transaction(self) -> Transaction:
        return Transaction(
            id=str(uuid.uuid4()),
            amount=round(random.uniform(10.0, 10000.0), 2),
            currency=random.choice(self.currencies),
            timestamp=datetime.now() - timedelta(days=random.randint(0, 30)),
            description=random.choice(self.descriptions) + f" #{random.randint(1000, 9999)}",
            entity_id=random.choice(self.entities),
            reference_id=f"REF-{random.randint(100000, 999999)}"
        )

    def generate_match_pair(self) -> Tuple[Transaction, Transaction]:
        """Generates a positive match pair with realistic noise."""
        tx1 = self._generate_base_transaction()
        
        # Clone tx1 to create tx2 with slight variations
        tx2 = tx1.model_copy()
        tx2.id = str(uuid.uuid4())
        
        # Noise: Amount (rarely different, but possible due to fees/FX)
        # Increased probability of small differences
        if random.random() < 0.15:
            # 1-2% variation
            tx2.amount = round(tx1.amount * random.uniform(0.98, 1.02), 2)
            
        # Noise: Timestamp (usually within seconds/minutes, sometimes hours)
        # Allow for exact matches (0 offset) sometimes
        if random.random() < 0.2:
            time_offset = 0
        else:
            time_offset = random.randint(-3600, 7200) # -1 hour to +2 hours
        tx2.timestamp = tx1.timestamp + timedelta(seconds=time_offset)
        
        # Noise: Description (typos, extra text, truncation)
        if random.random() < 0.4:
            if len(tx1.description) > 10:
                tx2.description = tx1.description[:10] # Truncate
            else:
                tx2.description = tx1.description.replace("Payment", "Pymt")
        
        # Noise: Reference ID (partial match)
        if tx1.reference_id and random.random() < 0.2:
             tx2.reference_id = tx1.reference_id[:-2] # Drop last 2 chars

        # Entity: Usually different for inter-bank, same for intra-bank
        # We randomize this to ensure model learns to handle both
        if random.random() < 0.5:
             tx2.entity_id = random.choice([e for e in self.entities if e != tx1.entity_id])

        return tx1, tx2

    def generate_non_match_pair(self) -> Tuple[Transaction, Transaction]:
        """Generates a negative pair (different transactions). Includes HARD NEGATIVES."""
        tx1 = self._generate_base_transaction()
        
        # 30% chance of a "Hard Negative" (looks similar but isn't)
        if random.random() < 0.3:
            tx2 = tx1.model_copy()
            tx2.id = str(uuid.uuid4())
            
            # Change ONE critical thing to make it a non-match
            change_type = random.choice(["amount", "date", "entity"])
            
            # Apply some base noise to other fields so it's not "Perfect except X"
            # This prevents "Exact Time Match" from becoming a signal for Hard Negatives
            time_offset = random.randint(-60, 60)
            tx2.timestamp = tx1.timestamp + timedelta(seconds=time_offset)
            
            if change_type == "amount":
                # Same everything else, but amount is different
                tx2.amount = round(tx1.amount * random.uniform(1.5, 2.0), 2)
            elif change_type == "date":
                # Same amount/desc, but different date (e.g. recurring payment)
                tx2.timestamp = tx1.timestamp - timedelta(days=30)
            elif change_type == "entity":
                # Same amount/desc/date, but totally wrong entity (unlikely but possible fraud/error)
                tx2.entity_id = "UNKNOWN_ENTITY"
                
            # Ensure reference is different for hard negatives usually
            tx2.reference_id = f"REF-{random.randint(100000, 999999)}"
        else:
            # Random non-match
            tx2 = self._generate_base_transaction()
            while abs(tx1.amount - tx2.amount) < 1.0:
                 tx2 = self._generate_base_transaction()
                 
        return tx1, tx2

    def generate_dataset(self, num_pairs: int = 1000, match_ratio: float = 0.5) -> pd.DataFrame:
        data = []
        for _ in range(num_pairs):
            if random.random() < match_ratio:
                tx1, tx2 = self.generate_match_pair()
                label = 1
            else:
                tx1, tx2 = self.generate_non_match_pair()
                label = 0
            
            data.append({
                "tx1": tx1,
                "tx2": tx2,
                "label": label
            })
        return pd.DataFrame(data)

if __name__ == "__main__":
    gen = DataGenerator()
    df = gen.generate_dataset(10)
    print(df.head())
