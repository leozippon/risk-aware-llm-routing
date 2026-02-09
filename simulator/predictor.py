"""
Predictor module
"""
import pickle
import numpy as np
import torch
from typing import List
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from .config import Config, MODEL_LIST, MODEL_MAP, BASE_METRICS, NUM_MODELS, NUM_METRICS
from .request import Request


class BasePredictor:
    """Base predictor class"""
    
    def __init__(self, config: Config):
        self.name = "Base"
        self.config = config
        self.latency = 0.0
        self._load_common_artifacts()
        
    def _load_common_artifacts(self):
        try:
            with open(self.config.scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            with open(self.config.target_cols_path, 'rb') as f:
                self.target_cols_from_training = pickle.load(f)
        except FileNotFoundError:
            self.scaler = None
            self.target_cols_from_training = None
            
        self.col_to_matrix_map = {}
        metric_map = {name: i for i, name in enumerate(BASE_METRICS)}
        
        if hasattr(self, 'target_cols_from_training') and self.target_cols_from_training:
            for vec_idx, col_name in enumerate(self.target_cols_from_training):
                for m_name in MODEL_LIST:
                    if col_name.startswith(m_name):
                        metric_name = col_name[len(m_name)+1:]
                        if metric_name in metric_map:
                            self.col_to_matrix_map[vec_idx] = (MODEL_MAP[m_name], metric_map[metric_name])
                            break
                            
    def _fill_req_features(self, requests: List[Request], predictions_raw: np.ndarray):
        for i, req in enumerate(requests):
            raw_pred_vector = predictions_raw[i]
            pred_matrix = np.zeros((NUM_MODELS, NUM_METRICS))
            for vec_idx, (row_idx, col_idx) in self.col_to_matrix_map.items():
                pred_matrix[row_idx][col_idx] = raw_pred_vector[vec_idx]
            req.predicted_features = pred_matrix
            
    def predict(self, requests: List[Request]):
        raise NotImplementedError


class GroundTruthPredictor(BasePredictor):
    """Predictor using ground truth labels"""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.name = "GroundTruth"
        self.latency = config.PREDICTOR_LATENCY_GT
        
    def predict(self, requests: List[Request]):
        for req in requests:
            if req.predicted_features is not None:
                continue
            pred_matrix = np.zeros((NUM_MODELS, NUM_METRICS))
            for model_name in MODEL_LIST:
                model_idx = MODEL_MAP[model_name]
                if model_name in req.candidates_data:
                    data = req.candidates_data[model_name]
                    pred_matrix[model_idx, 0] = data['log_response_len_mean']
                    pred_matrix[model_idx, 1] = data['log_response_len_std']
                    pred_matrix[model_idx, 2] = data['accuracy']
                else:
                    pred_matrix[model_idx, :] = [5.0, 0.1, 0.5]
            req.predicted_features = pred_matrix


class DeBERTaPredictor(BasePredictor):
    """DeBERTa neural network predictor"""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.name = "DeBERTa"
        self.latency = config.PREDICTOR_LATENCY_NN
        print(f"[{self.name}] Loading from: {config.deberta_predictor_path}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(config.deberta_predictor_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            config.deberta_predictor_path
        ).to(config.device).eval()
            
    @torch.no_grad()
    def predict(self, requests: List[Request]):
        reqs_to_predict = [r for r in requests if r.predicted_features is None]
        if not reqs_to_predict:
            return
        texts = [r.raw_text for r in reqs_to_predict]
        inputs = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=128
        ).to(self.config.device)
        logits_scaled = self.model(**inputs).logits
        preds_raw = self.scaler.inverse_transform(logits_scaled.cpu().numpy())
        self._fill_req_features(reqs_to_predict, preds_raw)


class MLPredictor(BasePredictor):
    """TF-IDF + Ridge machine learning predictor"""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.name = "TFIDF+Ridge"
        self.latency = config.PREDICTOR_LATENCY_ML
        print(f"[{self.name}] Loading ML models...")
        
        with open(config.ml_vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        with open(config.ml_model_path, 'rb') as f:
            self.model = pickle.load(f)
            
    def predict(self, requests: List[Request]):
        reqs_to_predict = [r for r in requests if r.predicted_features is None]
        if not reqs_to_predict:
            return
        texts = [r.raw_text for r in reqs_to_predict]
        texts_tfidf = self.vectorizer.transform(texts)
        preds_raw = self.scaler.inverse_transform(self.model.predict(texts_tfidf))
        self._fill_req_features(reqs_to_predict, preds_raw)
