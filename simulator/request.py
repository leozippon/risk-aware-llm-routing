"""
Request data structures
"""
from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import numpy as np


class RequestStatus:
    """Request status"""
    WAITING_FOR_PREDICTION = 0
    WAITING_FOR_SCHEDULING = 1
    PREFILLING = 2
    DECODING = 3
    COMPLETED = 4


@dataclass
class Request:
    """LLM request"""
    id: str
    raw_text: str
    prompt_len: int = 0
    prompt_len_dict: Dict[str, int] = field(default_factory=dict)
    candidates_data: Dict[str, Any] = field(default_factory=dict)
    predicted_features: Optional[np.ndarray] = None
    status: int = RequestStatus.WAITING_FOR_PREDICTION
    assigned_model: Optional[str] = None
    actual_response_len: int = 0
    is_correct: int = 0
    
    prefill_progress_pct: float = 0.0
    decode_progress_pct: float = 0.0
    
    arrival_time: float = 0.0
    prediction_start_time: float = 0.0
    prediction_end_time: float = 0.0
    schedule_start_time: float = 0.0
    schedule_end_time: float = 0.0
    prefill_start_time: float = 0.0
    prefill_end_time: float = 0.0
    decode_start_time: float = 0.0
    decode_end_time: float = 0.0
