from dataclasses import dataclass, field
from typing import Optional, List

@dataclass
class training_log_entity:

    ID : Optional[str] = None
    trainer_global_step : Optional[str] = None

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
    completion_embedding_shape : Optional[str] = None
    completion_loss : Optional[float] = None

    accuracy_reward : Optional[float] = None
    accuracy_reward_after_coefficient : Optional[float] = 0.0

    iit_reward_raw : Optional[float] = None
    iit_reward : Optional[float] = None
    iit_reward_after_coefficient : Optional[float] = 0.0

    accuracy : Optional[bool] = None

    def equal(self, x) -> bool:
        if self.sample_ID != x.sample_ID:
            return False
        if self.split != x.split:
            return False
        if self.completion != x.completion:
            return False
        
        return True

    def validate(self): 
        if self.sample_ID is None:
            raise Exception('Sample ID is required')
        if self.prompt is None or len(self.prompt) == 0:
            raise Exception('prompt is required')
        if self.split is None:
            raise Exception('split is required')
        if self.target is None:
            raise Exception('target is required')



