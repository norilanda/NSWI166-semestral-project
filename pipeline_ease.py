import numpy as np
import pandas as pd

from plugins.fastcompare.algo.algorithm_base import Parameter, ParameterType
from .ease import EASE 

class PipelineEASEBase(EASE):
    """
    Base class that handles the shared MMR and Calibration logic, 
    as well as score normalization.
    """
    def __init__(self, loader, positive_threshold, l2, n1=200, n2=50, lambda_cal=0.8, lambda_div=0.8, **kwargs):
        super().__init__(loader, positive_threshold, l2, **kwargs)
        self._n1 = n1
        self._n2 = n2

        # Trade-off weights
        self._lambda_cal = lambda_cal
        self._lambda_div = lambda_div

    @classmethod
    def parameters(cls):
        # Parameters for the EasyStudy UI
        return [
            Parameter("l2", ParameterType.FLOAT, 500, help="L2-norm regularization"),
            Parameter("positive_threshold", ParameterType.FLOAT, 2.5, help="Threshold for conversion"),
            Parameter("n1", ParameterType.INT, 200, help="Initial candidate pool size from base EASE"),
            Parameter("n2", ParameterType.INT, 50, help="Candidate pool size after the first post-processing step"),
            Parameter("lambda_cal", ParameterType.FLOAT, 0.8, help="Tradeoff for Calibration (0=Relevance, 1=Calibration)"),
            Parameter("lambda_div", ParameterType.FLOAT, 0.8, help="Tradeoff for Diversity (0=Relevance, 1=Diversity)"),
        ]

    def _get_ease_scores(self, selected_items):
        """Reconstruct raw EASE scores for all items."""
        user_vector = np.zeros((self._items_count,))
        for i in selected_items:
            user_vector[i] = 1.0
        preds = np.tensordot(
            np.array(user_vector, dtype=np.float32), self._weights, 1
        )
        return preds

    def _get_sim(self, c, s):
        """Helper to get similarity between item c and s from distance matrix."""
        try:
            mat = self._loader.distance_matrix
            # Handle both pandas DataFrame and numpy array structures
            if hasattr(mat, "iloc"):
                dist = mat.iloc[c, s]
            else:
                dist = mat[c, s]
            return 1.0 - float(dist)
        except Exception:
            return 0.0 # Fallback if distance matrix lookup fails

    def _mmr(self, candidates_pool, scores, target_k, lambda_div):
        """Maximal Marginal Relevance (Diversification)."""
        selected = []
        pool = list(candidates_pool)
        
        while len(selected) < target_k and pool:
            if not selected:
                # First item is just the one with the highest relevance score
                best_item = max(pool, key=lambda x: scores[x])
            else:
                best_item = None
                best_mmr = -float('inf')
                for c in pool:
                    # Maximum similarity to already selected items
                    max_sim = max(self._get_sim(c, s) for s in selected)
                    
                    # MMR Formula
                    mmr_score = (1 - lambda_div) * scores[c] - lambda_div * max_sim
                    
                    if mmr_score > best_mmr:
                        best_mmr = mmr_score
                        best_item = c
            
            selected.append(best_item)
            pool.remove(best_item)
            
        return selected

    def _calibration(self, candidates_pool, scores, target_k, lambda_cal, selected_items):
        """Steck's Calibration based on KL-Divergence."""
        selected = []
        pool = list(candidates_pool)

        # 1. Calculate Target Distribution P (User's historical genres)
        p_counts = {}
        for item in selected_items:
            cats = self._loader.get_item_index_categories(item)
            if cats is None: continue
            for c in cats:
                p_counts[c] = p_counts.get(c, 0) + 1
        
        total_p = sum(p_counts.values())
        if total_p == 0:
            # Fallback: if user has no genre history, fallback to highest relevance
            return sorted(pool, key=lambda x: scores[x], reverse=True)[:target_k]
        
        P = {c: count/total_p for c, count in p_counts.items()}

        # 2. Iteratively build the list
        while len(selected) < target_k and pool:
            best_item = None
            best_score = -float('inf')

            # Pre-calculate current distribution of already selected items
            q_counts_base = {}
            for item in selected:
                cats = self._loader.get_item_index_categories(item)
                if cats is None: continue
                for cat in cats:
                    q_counts_base[cat] = q_counts_base.get(cat, 0) + 1
            
            # Evaluate each candidate
            for c in pool:
                q_counts = q_counts_base.copy()
                cats = self._loader.get_item_index_categories(c)
                if cats is not None:
                    for cat in cats:
                        q_counts[cat] = q_counts.get(cat, 0) + 1
                        
                total_q = sum(q_counts.values())
                Q_c = {cat: count/total_q for cat, count in q_counts.items()} if total_q > 0 else {}
                
                # KL Divergence: sum P * log(P/Q)
                kl = 0.0
                for cat, p_val in P.items():
                    q_val = Q_c.get(cat, 0.0)
                    q_adj = max(q_val, 0.01) # Avoid division by zero
                    kl += p_val * np.log(p_val / q_adj)
                    
                # Calibration Formula (minimize KL -> subtract it)
                cal_score = (1 - lambda_cal) * scores[c] - lambda_cal * kl
                
                if cal_score > best_score:
                    best_score = cal_score
                    best_item = c
            
            selected.append(best_item)
            pool.remove(best_item)

        return selected

    def _get_normalized_top_n1(self, selected_items, filter_out_items):
        """Gets the Top N1 candidates and normalizes their EASE scores to [0,1]."""
        rat = pd.DataFrame({"item": selected_items}).set_index("item", drop=False)
        candidates = np.setdiff1d(self._all_items, rat.item.unique())
        candidates = np.setdiff1d(candidates, filter_out_items)
        
        preds = self._get_ease_scores(selected_items)
        
        candidates_by_prob = sorted(((preds[cand], cand) for cand in candidates), reverse=True)
        top_n1_candidates = [x for _, x in candidates_by_prob][:self._n1]
        
        # Min-Max Normalization to [0, 1] so 'lambda' behaves predictably
        min_s = min(preds[c] for c in top_n1_candidates)
        max_s = max(preds[c] for c in top_n1_candidates)
        
        if max_s > min_s:
            norm_scores = {c: (preds[c] - min_s)/(max_s - min_s) for c in top_n1_candidates}
        else:
            norm_scores = {c: 1.0 for c in top_n1_candidates}
            
        return top_n1_candidates, norm_scores, candidates


class CalDivEASE(PipelineEASEBase):
    @classmethod
    def name(cls):
        return "Cal to Div EASE Pipeline"

    def predict(self, selected_items, filter_out_items, k):
        if not selected_items:
            # Fallback for completely new user
            candidates = np.setdiff1d(self._all_items, filter_out_items)
            return np.random.choice(candidates, size=k, replace=False).tolist()

        top_n1, norm_scores, _ = self._get_normalized_top_n1(selected_items, filter_out_items)

        # Pipeline A: Calibration THEN Diversification
        # Step 1: Calibration (Reduces N1 down to N2)
        n2_candidates = self._calibration(top_n1, norm_scores, self._n2, self._lambda_cal, selected_items)
        
        # Step 2: MMR (Reduces N2 down to K final items)
        final_k = self._mmr(n2_candidates, norm_scores, k, self._lambda_div)

        return final_k


class DivCalEASE(PipelineEASEBase):
    @classmethod
    def name(cls):
        return "Div to Cal EASE Pipeline"

    def predict(self, selected_items, filter_out_items, k):
        if not selected_items:
            # Fallback for completely new user
            candidates = np.setdiff1d(self._all_items, filter_out_items)
            return np.random.choice(candidates, size=k, replace=False).tolist()

        top_n1, norm_scores, _ = self._get_normalized_top_n1(selected_items, filter_out_items)

        # Pipeline B: Diversification THEN Calibration
        # Step 1: MMR (Reduces N1 down to N2)
        n2_candidates = self._mmr(top_n1, norm_scores, self._n2, self._lambda_div)
        
        # Step 2: Calibration (Reduces N2 down to K final items)
        final_k = self._calibration(n2_candidates, norm_scores, k, self._lambda_cal, selected_items)

        return final_k