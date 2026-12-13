from src.inference.iit_learnability.calculate_iit_reward.iit_learnability_calculate_iit_reward import iit_learnability_calculate_iit_reward
from src.inference.iit_learnability.self_consistency.logger.iit_learnability_logger import iit_learnability_logger
from src.inference.iit_learnability.calculate_iit_reward.logger.iit_learnability_calculate_logger import iit_learnability_calculate_logger

class iit_learnability_calculate_iit_reward_openthought_deepSeek_r1_distill_qwen_7b(iit_learnability_calculate_iit_reward): 

    def __init__(self, n_processes: int, batch_size: int) -> None:
        super().__init__(n_processes, batch_size)
 
    def create_logger_self_consistency(self, run_number) -> iit_learnability_logger:
        return iit_learnability_logger(log_file_name = f'logs/iit_learnability/open_thoughts/deepSeek_r1_distill_qwen_7b/run_{run_number}/iit_learnability_openthought_deepSeek_r1_distill_qwen_7b.parquet')

    def create_logger(self, run_number) -> iit_learnability_calculate_logger:
        return iit_learnability_calculate_logger(log_file_name = f'logs/iit_learnability/open_thoughts/deepSeek_r1_distill_qwen_7b/run_{run_number}/iit_learnability_calculate_iit_reward_openthought_deepSeek_r1_distill_qwen_7b.parquet')


t = iit_learnability_calculate_iit_reward_openthought_deepSeek_r1_distill_qwen_7b(n_processes=50, batch_size=4)
t.calculate_iit_reward(from_run_number=1, to_run_number=2)

