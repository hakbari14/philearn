from src.inference.predictability.training.iit_reward_predictability_mlp import iit_reward_predictability_mlp
from src.inference.predictability.training.iit_reward_predictability_logistic_regression import iit_reward_predictability_logistic_regression
from src.inference.iit_learnability.calculate_iit_reward.logger.iit_learnability_calculate_logger import iit_learnability_calculate_logger
from src.inference.iit_learnability.self_consistency.logger.iit_learnability_logger import iit_learnability_logger
from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Dict
from tqdm import tqdm

class iit_predictive_learnability(ABC): 

    def __init__(self, num_subsets: int = 100, test_size: float = 0.2, low_high_ratio: float = 0.1, seed: int = 42):
        self.num_subsets = num_subsets
        self.test_size = test_size
        self.low_high_ratio = low_high_ratio
        self.seed = seed

    def predict(self, from_run_number: int , to_run_number: int) -> None:
        for run_number in range(from_run_number,to_run_number):
            print(f"{'*' * 100}  Run Number {run_number}  {'*' * 100}")
            
            df = self.transfer_representations(run_number)
            results = []

            # learner = iit_reward_predictability_logistic_regression(dataframe = df, low_high_ratio = self.low_high_ratio, test_size = self.test_size)
            # results.extend(learner.run())

            learner = iit_reward_predictability_mlp(dataframe = df, low_high_ratio = self.low_high_ratio, test_size = self.test_size)
            results.extend(learner.run())

            columns = ["Model", "Reward", "R2", "Spearman","Auroc","pairwise_ranking","Accuracy"]
            df = pd.DataFrame(results)[columns]
            df = df.sort_values(by=["Reward", "Model"], ascending=True,).reset_index(drop=True)
            print(df.to_string(index=False, na_rep="N/A",
                formatters={
                    "R2": lambda x: f"{x:.4f}",
                    "Spearman": lambda x: f"{x:.4f}",
                    "Auroc": lambda x: f"{x:.4f}",
                    "pairwise_ranking": lambda x: f"{x:.4f}",
                    "Accuracy": lambda x: f"{x:.4f}",
                },
            ))
            
            print(f"{'*' * 210}")

    def reward_analysis(self, from_run_number: int , to_run_number: int) -> None:
        for run_number in range(from_run_number,to_run_number):
            print(f"{'*' * 100}  Run Number {run_number}  {'*' * 100}")
            
            logger = self.create_logger(run_number)
            df = pd.read_parquet(logger.filename)

            self.print_alpha_hyperparameter(df)
            self.test(df)

    def test(self, df, show_std: bool = False) -> pd.DataFrame:
        n_values = [1, 2, 4, 8, 16, 32, 64, 128]
        table_rows = []

        reward_settings = (df["IIT_Reward_Settings"].unique().tolist())
        for index, reward_setting in enumerate(tqdm(reward_settings, desc="Best Of N Rewards")):
            row = {"IIT_Reward_Settings" : reward_setting}
            for n in n_values:
                result = self.best_of_n_statistics(df = df, reward_setting = reward_setting, n = n, setting_index = index)
                row[f"N={n}"] = result["mean"]
                if show_std:
                    row[f"N={n}_STD"] = result["std"]

            table_rows.append(row)

        result_df = pd.DataFrame(table_rows)
        print("\nBest-of-N Reward Comparison (Raw)")
        print("=" * 120)
        print(result_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
        print("=" * 120)
        return result_df

    def print_alpha_hyperparameter(self, df) -> pd.DataFrame:
        result = (
            df.groupby("IIT_Reward_Settings")["IIT_Reward_Raw"]
            .quantile(0.5)
            .reset_index(name="Quantile_50")
        )

        result["Alpha"] = (np.log(2) / result["Quantile_50"].replace(0, np.nan))
        print(result.to_string(index=False))
        return result

    def best_of_n_statistics(self, df, reward_setting: str, n: int, setting_index: int) -> Dict:
        rng = np.random.default_rng(self.seed + n * 1000 + setting_index)
        reward_df = df[df["IIT_Reward_Settings"] == reward_setting]

        prompt_scores = []
        grouped = reward_df.groupby("Sample_ID", sort=False)
        for _, prompt_df in grouped:
            values = prompt_df["IIT_Reward_Raw"].to_numpy(dtype=float)
            values = values[np.isfinite(values)]

            if len(values) < n: continue

            score = self._prompt_best_of_n(values = values, n = n, rng = rng)
            prompt_scores.append(score)

        if len(prompt_scores) == 0:
            raise ValueError(
                f"No prompt has at least {n} valid samples "
                f"for reward setting '{reward_setting}'."
            )

        prompt_scores = np.asarray(prompt_scores, dtype=float)
        mean = np.mean(prompt_scores)

        if len(prompt_scores) > 1:
            std = np.std(prompt_scores, ddof=1)
        else:
            std = 0.0

        return {
            "N": n,
            "IIT_Reward_Settings": reward_setting,
            "mean": float(mean),
            "std": float(std),
        }
    
    def _prompt_best_of_n(self, values: np.ndarray, n: int, rng: np.random.Generator) -> float:
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]

        num_samples = len(values)
        if num_samples < n:
            raise ValueError(
                f"Only {num_samples} valid samples are available, "
                f"but N={n}."
            )

        if num_samples == n:
            return float(np.max(values))

        subset_max_values = np.empty(self.num_subsets, dtype=float)
        for i in range(self.num_subsets):
            indices = rng.choice(num_samples, size=n, replace=False)
            subset_max_values[i] = np.max(values[indices])

        return float(np.mean(subset_max_values))


    def transfer_representations(self, run_number: int) -> pd.DataFrame:
        logger = self.create_logger(run_number)
        source_df = pd.read_parquet(logger.filename)

        self_consistency_logger = self.create_logger_self_consistency(run_number)
        target_df = pd.read_parquet(self_consistency_logger.filename)

        representation_map = target_df.set_index("ID")["Completion_Mean_Representation"]
        result_df = source_df.copy()
        result_df["Completion_Mean_Representation"] = result_df["Self_Consistency_ID"].map(representation_map)
        return result_df
    
    @abstractmethod
    def create_logger_self_consistency(self, run_number: int) -> iit_learnability_logger:
        pass

    @abstractmethod
    def create_logger(self, run_number) -> iit_learnability_calculate_logger:
        pass

