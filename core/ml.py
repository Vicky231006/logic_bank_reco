import os
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from typing import List, Tuple, Dict
from reconciliation_engine.core.types import Transaction, Decision
from reconciliation_engine.core.features import extract_features
from reconciliation_engine.data.generator import DataGenerator

MODEL_PATH = "reconciliation_engine/model_artifacts/rf_model.joblib"
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

class ReconciliationEngine:
    def __init__(self):
        self.model = None
        self.feature_names = [
            "amt_abs_diff", "amt_relative_diff", "time_diff_sec",
            "desc_similarity", "ref_similarity", "same_entity", "currency_match"
        ]
        self.load_model()

    def train(self, num_samples: int = 10000):
        """
        Generates data and trains the model.
        
        METRICS GUIDANCE:
        The printed metrics are based on SYNTHETIC data. 
        Real-world performance may vary. 
        Monitor 'Confidence' distribution in production.
        """
        print(f"Generating {num_samples} samples...")
        gen = DataGenerator()
        df = gen.generate_dataset(num_samples)
        
        # Extract features for all pairs
        X_list = []
        y_list = []
        
        for _, row in df.iterrows():
            feats = extract_features(row['tx1'], row['tx2'])
            # Ensure order matches feature_names
            X_list.append([feats[name] for name in self.feature_names])
            y_list.append(row['label'])
            
        X = np.array(X_list)
        y = np.array(y_list)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Training RandomForestClassifier...")
        self.model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        print("Model Evaluation:")
        print(classification_report(y_test, y_pred))
        
        # Save
        joblib.dump(self.model, MODEL_PATH)
        print(f"Model saved to {MODEL_PATH}")

    def load_model(self):
        if os.path.exists(MODEL_PATH):
            self.model = joblib.load(MODEL_PATH)
        else:
            print("No model found. Please train first.")

    def predict(self, tx1: Transaction, tx2: Transaction) -> Tuple[Decision, float, List[str]]:
        if not self.model:
            raise ValueError("Model not loaded. Call train() first.")
            
        features = extract_features(tx1, tx2)
        X_input = np.array([[features[name] for name in self.feature_names]])
        
        # Get probability of class 1 (Match)
        prob = self.model.predict_proba(X_input)[0][1]
        
        # Decision Logic (Threshold 0.95)
        decision = Decision.AUTO_RESOLVE if prob >= 0.95 else Decision.ESCALATE
        
        # Explainability
        explanation = self._explain(features, prob)
        
        return decision, float(prob), explanation

    def _explain(self, features: Dict[str, float], prob: float) -> List[str]:
        """
        Generates human-readable explanations based on feature values.
        Context-aware: Suppresses weak positive signals if overall confidence is low.
        """
        reasons = []
        is_match = prob >= 0.95
        is_very_low = prob < 0.2
        
        if is_match:
            reasons.append(f"High confidence match ({prob:.2%}).")
        else:
            reasons.append(f"Low confidence match ({prob:.2%}) - Requires Review.")

        # Amount Logic
        if features['amt_abs_diff'] == 0.0:
            if not is_very_low: reasons.append("Exact amount match.")
        elif features['amt_relative_diff'] < 0.01:
            if not is_very_low: reasons.append(f"Amount very close (Diff: {features['amt_abs_diff']:.2f}).")
        else:
            reasons.append(f"Significant amount mismatch (Diff: {features['amt_abs_diff']:.2f}).")
            
        # Time Logic
        if features['time_diff_sec'] < 60:
            if not is_very_low: reasons.append("Transactions occurred within 1 minute.")
        elif features['time_diff_sec'] < 3600:
            if not is_very_low: reasons.append("Transactions occurred within 1 hour.")
        elif is_match: 
            # Only mention large time gaps if we decided it's a match anyway (unusual but possible)
            reasons.append(f"Large time gap ({features['time_diff_sec']:.0f} sec) but other features strong.")
            
        # Text Logic (Context Aware)
        # If it's a non-match, we only highlight text similarity if it's VERY strong (confusing factor)
        # or if it's a match, we use it as supporting evidence.
        
        if features['desc_similarity'] > 0.9:
            if not is_very_low: reasons.append("Strong description similarity.")
        elif features['desc_similarity'] < 0.5 and not is_match:
            reasons.append("Descriptions differ significantly.")
            
        if features['ref_similarity'] == 1.0:
            if not is_very_low: reasons.append("Exact reference ID match.")
        elif features['ref_similarity'] > 0.8:
            if not is_very_low: reasons.append("High reference ID similarity.")
        elif features['ref_similarity'] < 0.5 and not is_match:
             # Only mention mismatching refs if we are rejecting
             pass 
            
        # Entity/Currency
        if features['currency_match'] == 0.0:
            reasons.append("CRITICAL: Currency mismatch.")
        
        if features['same_entity'] == 0.0:
            reasons.append("Inter-entity reconciliation (Cross-Bank).")
            
        return reasons

if __name__ == "__main__":
    # Quick test
    engine = ReconciliationEngine()
    engine.train(1000)
