from src.utils.logger import logger
from src.inference.iit_learnability.self_consistency.logger.iit_learnability_log_entity import iit_learnability_log_entity
import pandas as pd 
import numpy as np 
import pyarrow as pa

class iit_learnability_logger(logger): 

    def __init__(self, filename) -> None:
        super().__init__(
            filename=filename,
            compression_level=9,
            buffer_size=1024,

            column_types={
                "ID": pa.string(),
                "Sample_ID": pa.string(),
                "problem_id": pa.string(),
                "Split": pa.string(),
                "Question": pa.string(),
                "Prompt": pa.string(),
                "Target": pa.string(),

                "Completion": pa.string(),
                "Token_Count": pa.int64(),
                "Final_Answer": pa.string(),
                "Compared_Final_Answer": pa.string(),
                "Accuracy": pa.bool_(),

                "Completion_Mean_Representation": pa.list_(pa.list_(pa.float32())),
                "IIT_Completion_Embedding_3": pa.list_(pa.list_(pa.float32())),
                "IIT_Completion_Embedding_4": pa.list_(pa.list_(pa.float32())),
                "IIT_Completion_Embedding_5": pa.list_(pa.list_(pa.float32())),
            }
        )

    def load_logs_list(self) -> list[iit_learnability_log_entity]:
        df = pd.read_parquet(self.filename)

        log_list: list[iit_learnability_log_entity] = []
        for _, a_row in df.iterrows():
            log = iit_learnability_log_entity()
            log.ID = a_row["ID"]
            log.split = a_row["Split"]
            log.sample_ID = a_row["Sample_ID"]
            log.problem_id = a_row["problem_id"]
            log.question = a_row["Question"]
            log.prompt = a_row["Prompt"]
            log.target = a_row["Target"]
            log.completion = a_row["Completion"]
            log.token_count = a_row["Token_Count"]
            log.final_answer = a_row["Final_Answer"]
            log.compared_final_answer = a_row["Compared_Final_Answer"]
            log.accuracy = a_row["Accuracy"]
            
            iit_completion_embedding_3 = a_row["IIT_Completion_Embedding_3"]
            if iit_completion_embedding_3 is not None:
                log.iit_completion_embedding_3 = np.stack(iit_completion_embedding_3)

            iit_completion_embedding_4 = a_row["IIT_Completion_Embedding_4"]
            if iit_completion_embedding_4 is not None:
                log.iit_completion_embedding_4 = np.stack(iit_completion_embedding_4)

            iit_completion_embedding_5 = a_row["IIT_Completion_Embedding_5"]
            if iit_completion_embedding_5 is not None:
                log.iit_completion_embedding_5 = np.stack(iit_completion_embedding_5)

            completion_mean_representation = a_row["Completion_Mean_Representation"]
            if completion_mean_representation is not None:
                log.completion_mean_representation = np.stack(completion_mean_representation)
            
            log_list.append(log)

        return log_list
    
    def convert_and_append(self, log_list: list[iit_learnability_log_entity]) -> None: 
        records = []
        for log in log_list:
            b = { 
                'ID': log.ID, 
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
                'Accuracy': log.accuracy, 
                
                'IIT_Completion_Embedding_3': log.iit_completion_embedding_3.tolist() if log.iit_completion_embedding_3 is not None else None, 
                'IIT_Completion_Embedding_4': log.iit_completion_embedding_4.tolist() if log.iit_completion_embedding_4 is not None else None, 
                'IIT_Completion_Embedding_5': log.iit_completion_embedding_5.tolist() if log.iit_completion_embedding_5 is not None else None, 

                'Completion_Mean_Representation': log.completion_mean_representation.tolist() if log.completion_mean_representation is not None else None, 
                }
            records.append(b)
            
        self.append(records)

