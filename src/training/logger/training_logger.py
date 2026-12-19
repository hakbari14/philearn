from src.training.logger.training_log_entity import training_log_entity
import os
import csv

class training_logger: 

    def __init__(self, filename):
        self.filename = filename
        if self.filename is None:
            raise Exception('filename is required')

        os.makedirs(os.path.dirname(filename), exist_ok = True)
        if not os.path.exists(filename):
            with open(filename, "w", newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames = self.get_fieldnames())
                writer.writeheader()
                csvfile.close()

        self.log_list: list[training_log_entity] = []
        
    def write_to_log_file(self): 
        if len(self.log_list) == 0:
            return 
        
        try:
            with open(self.filename, "a", newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames = self.get_fieldnames())
                writer.writerows(self.convert_buffer())
                csvfile.close()
        except Exception as e:
            print(f"[WARN] Could not logs to CSV: {e}")

        self.clear_buffer()
        return None

    def convert_buffer(self) -> None: 
        records = []
        for log in self.get_buffer():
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
            
        return records

    def get_fieldnames(self): 
        return [ 
                'ID', 
                'Trainer_Global_Step', 
                'Split', 
                'Sample_ID', 
                'problem_id', 
                'Question', 
                'Prompt', 
                'Target', 
                'Completion', 
                'Token_Count', 
                'Final_Answer',
                'Compared_Final_Answer',
                'Completion_Embedding_Shape',
                'Completion_Loss',
                'Accuracy_Reward',
                'Accuracy_Reward_After_Coefficient',
                'Accuracy',
                'IIT_Reward_Raw',
                'IIT_Reward',
                'IIT_Reward_After_Coefficient',
                ]

    def add_buffer(self, log_list: list[training_log_entity]) -> None: 
        self.log_list.extend(log_list)
        
    def get_buffer(self) -> list[training_log_entity]: 
        return self.log_list

    def clear_buffer(self) -> None: 
        self.log_list = []
        
