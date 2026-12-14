from dataclasses import dataclass
from src.utils.enums_class import training_type_enum, confidence_type_enum, confidence_reward_calculation_type_enum


@dataclass
class training_config:

    model_name: str
    training_type: training_type_enum 
    coefficient_accuracy_reward: float 
    
    def to_dict(self):
        return self.__dict__
    
    def validate(self): 
        if self.model_name is None:
            raise Exception('model_name is required')
        if self.training_type is None:
            raise Exception('training_type is required')
        
        if self.coefficient_accuracy_reward is None:
            raise Exception('coefficient_accuracy_reward is required')
    