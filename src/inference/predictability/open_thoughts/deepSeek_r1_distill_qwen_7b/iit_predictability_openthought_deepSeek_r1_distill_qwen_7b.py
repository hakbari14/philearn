from src.inference.predictability.iit_predictive_learnability import iit_predictive_learnability
from src.inference.iit_learnability.calculate_iit_reward.logger.iit_learnability_calculate_logger import iit_learnability_calculate_logger
from src.inference.iit_learnability.self_consistency.logger.iit_learnability_logger import iit_learnability_logger

class iit_predictability_openthought_deepSeek_r1_distill_qwen_7b(iit_predictive_learnability): 

    def __init__(self, n_processes: int, batch_size: int) -> None:
        super().__init__(n_processes, batch_size)
 
    def create_logger_self_consistency(self, run_number) -> iit_learnability_logger:
        return iit_learnability_logger(filename = f'logs/iit_learnability/open_thoughts/deepSeek_r1_distill_qwen_7b/run_{run_number}/iit_learnability_openthought_deepSeek_r1_distill_qwen_7b.parquet')

    def create_logger(self, run_number) -> iit_learnability_calculate_logger:
        return iit_learnability_calculate_logger(filename = f'logs/iit_learnability/open_thoughts/deepSeek_r1_distill_qwen_7b/run_{run_number}/iit_learnability_calculate_iit_reward_openthought_deepSeek_r1_distill_qwen_7b.parquet')


t = iit_predictability_openthought_deepSeek_r1_distill_qwen_7b(n_processes=50, batch_size=4)
t.predict(from_run_number=1, to_run_number=2)

