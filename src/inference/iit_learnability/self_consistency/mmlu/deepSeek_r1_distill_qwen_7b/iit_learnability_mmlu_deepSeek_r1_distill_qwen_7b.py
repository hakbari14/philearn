from src.inference.iit_learnability.self_consistency.iit_learnability_self_consistency import iit_learnability_self_consistency
from src.datasets.general.mmlu.mmlu_dataset import mmlu_dataset
from src.datasets.dataset_config import dataset_config
from src.inference.iit_learnability.self_consistency.logger.iit_learnability_logger import iit_learnability_logger

class iit_learnability_mmlu_deepSeek_r1_distill_qwen_7b(iit_learnability_self_consistency): 

    def __init__(self, modelname: str, num_sequences: int) -> None:
        super().__init__(modelname, num_sequences)
        

    def get_dataset(self) -> mmlu_dataset:
        if self.dataset is None:
            config = dataset_config(self.modelname)
            config.set_max_test_dataset_size_per_category(10)
            self.dataset = mmlu_dataset(config)
        return self.dataset

    def get_max_new_tokens(self) -> int:
        return 5000

    def create_logger(self, run_number) -> iit_learnability_logger:
        return iit_learnability_logger(filename = f'logs/iit_learnability/mmlu/deepSeek_r1_distill_qwen_7b/run_{run_number}/iit_learnability_mmlu_deepSeek_r1_distill_qwen_7b.parquet')


t = iit_learnability_mmlu_deepSeek_r1_distill_qwen_7b(modelname='deepseek-ai/DeepSeek-R1-Distill-Qwen-7B', num_sequences=128)
t.run(from_run_number=1, to_run_number=2)

