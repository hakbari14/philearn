from src.inference.predictability.iit_predictive_learnability import iit_predictive_learnability
from src.inference.iit_learnability.calculate_iit_reward.logger.iit_learnability_calculate_logger import iit_learnability_calculate_logger
from src.inference.iit_learnability.self_consistency.logger.iit_learnability_logger import iit_learnability_logger

class iit_predictability_openthought_deepSeek_r1_distill_qwen_7b(iit_predictive_learnability): 

    def __init__(self, num_subsets: int = 100, test_size: float = 0.2, low_high_ratio: float = 0.1, seed: int = 42) -> None:
        super().__init__(num_subsets, test_size, low_high_ratio, seed)
 
    def create_logger(self, run_number) -> iit_learnability_calculate_logger:
        return iit_learnability_calculate_logger(filename = f'logs/iit_learnability/open_thoughts/deepSeek_r1_distill_qwen_7b/run_{run_number}/iit_learnability_calculate_iit_reward_openthought_deepSeek_r1_distill_qwen_7b.parquet')

    def get_result_filename(self, run_number: int) -> str:
        return f'logs/iit_learnability/open_thoughts/deepSeek_r1_distill_qwen_7b/run_{run_number}/result_iit_learnability_openthought_deepSeek_r1_distill_qwen_7b.csv'


t = iit_predictability_openthought_deepSeek_r1_distill_qwen_7b()
t.predict(from_run_number=1, to_run_number=2)

