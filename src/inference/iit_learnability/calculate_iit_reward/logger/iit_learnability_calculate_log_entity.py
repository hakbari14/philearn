from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np 

@dataclass
class iit_learnability_calculate_log_entity:

    ID : Optional[int] = None
    self_consistency_ID : Optional[str] = None
    sample_ID : Optional[str] = None
    problem_id : Optional[str] = None
    split : Optional[str] = None
    question : Optional[str] = None
    prompt : Optional[str] = None
    target : Optional[str] = None

    completion : Optional[str] = None
    token_count : Optional[int] = None
    final_answer : Optional[str] = None
    compared_final_answer : Optional[str] = None
    accuracy : Optional[bool] = None

    representation_for_training: Optional[np.ndarray] = None
    iit_reward_settings : Optional[str] = None
    iit_reward_raw_actual : Optional[float] = 0.0
    iit_reward_raw : Optional[float] = 0.0
    iit_reward : Optional[float] = 0.0

    def equal(self, x):
        return self.ID == x.ID

    def validate(self): 
        if self.ID is None:
            raise Exception('ID is required')
        if self.self_consistency_ID is None:
            raise Exception('ID is required')
        
        if self.sample_ID is None:
            raise Exception('Sample ID is required')
        if self.prompt is None or len(self.prompt) == 0:
            raise Exception('prompt is required')
        if self.split is None:
            raise Exception('split is required')
        if self.target is None:
            raise Exception('target is required')
        
        if self.iit_reward_settings is None:
            raise Exception('iit_reward_settings is required')
        if self.iit_reward_raw is None:
            raise Exception('iit_reward_raw is required')
        if self.iit_reward is None:
            raise Exception('iit_reward is required')
        if self.representation_for_training is None:
            raise Exception('representation_for_training is required')
        
