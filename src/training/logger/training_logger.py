from src.utils.logger import logger
from src.training.logger.training_log_entity import training_log_entity

class training_logger(logger): 

    def __init__(self, filename) -> None:
        super().__init__(
            filename=filename,
            compression_level=9,
            buffer_size=1024,
        )

    def convert_and_append(self, log_list: list[training_log_entity]) -> None: 
        records = []
        for log in log_list:
            log.validate()
            b = { 
                'ID': log.ID, 
                'Trainer_Global_Step': log.trainer_global_step, 
                'Split': log.split, 
                'Sample_ID': log.sample_ID, 
                'problem_id': log.problem_id, 
                'Question': log.question, 
                'Prompt': log.prompt, 
                'Target': log.target, 
                'Completion': log.completion, 
                'Token_Count': log.token_count, 
                'Final_Answer': log.final_answer,
                'Compared_Final_Answer': log.compared_final_answer,
                'Completion_Embedding_Shape': log.completion_embedding_shape,
                'Completion_Loss': log.completion_loss,
                'Accuracy_Reward': log.accuracy_reward,
                'Accuracy_Reward_After_Coefficient': log.accuracy_reward_after_coefficient,
                'Accuracy': log.accuracy,
                'IIT_Reward_Raw': log.iit_reward_raw,
                'IIT_Reward': log.iit_reward,
                'IIT_Reward_After_Coefficient': log.iit_reward_after_coefficient,
                }
            records.append(b)
            
        self.append(records)
        self.flush()
