
from abc import ABC, abstractmethod
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict

import multiprocessing as mp
import logging

from src.inference.iit_learnability.self_consistency.logger.iit_learnability_logger import iit_learnability_logger
from src.inference.iit_learnability.self_consistency.logger.iit_learnability_log_entity import iit_learnability_log_entity
from src.inference.iit_learnability.calculate_iit_reward.logger.iit_learnability_calculate_logger import iit_learnability_calculate_logger
from src.inference.iit_learnability.calculate_iit_reward.logger.iit_learnability_calculate_log_entity import iit_learnability_calculate_log_entity

from src.integrated_information_theory.entity.iit_entity import iit_entity
from src.integrated_information_theory.config.intrinsic_information_config import intrinsic_information_config
from src.integrated_information_theory.config.integrated_information_config import integrated_information_config
from src.integrated_information_theory.config.integrated_information_theory_config import integrated_information_theory_config
from src.integrated_information_theory.intrinsic_information import intrinsic_information
from src.integrated_information_theory.integrated_information import integrated_information

from src.utils.enums_class import (
    ii_calculation_type_enum,
    tpm_creation_type_enum,
    last_layer_computation_type_enum,
    iit_layer_type_enum,
    iit_threashold_type_enum,
    ii_phi_type_enum,
    granularity_enum
)
import pandas as pd 


logging.basicConfig(
    filename="error.log",
    level=logging.ERROR,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


class iit_learnability_calculate_iit_reward(ABC):

    def __init__(self, n_processes: int, batch_size: int):
        self.n_processes = n_processes
        self.batch_size = batch_size

        if self.n_processes <= 0:
            raise ValueError("n_processes must be positive")

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")


    def calculate_iit_reward(self, from_run_number: int, to_run_number: int) -> None:
        for run_number in range(from_run_number, to_run_number):
            print(
                f"{'*' * 100} "
                f"Run Number {run_number} "
                f"{'*' * 100}"
            )

            self_consistency_logger = (self.create_logger_self_consistency(run_number))
            log_list: list[iit_learnability_log_entity] = (self_consistency_logger.load_logs_list())
            try:
                logger = self.create_logger(run_number)
                idx: int = 0
                for config in self.get_iit_config_list():
                    print(
                        f"{'*' * 100} "
                        f"{config.get_name()} "
                        f"{'*' * 100}"
                    )

                    result_list: list[iit_learnability_calculate_log_entity] = self.calculate_iit_reward_parallel(config, log_list)
                    for log in result_list:
                        log.ID = idx
                        idx += 1

                    logger.convert_and_append(result_list)
                    logger.flush()

                print(f"{'*' * 210}")
                
            finally:
                logger.close()

    def calculate_iit_reward_parallel(self, config: integrated_information_theory_config, log_list: list[iit_learnability_log_entity]) -> list[iit_learnability_calculate_log_entity]:
        if not log_list:
            return []

        result_list: list[iit_learnability_calculate_log_entity] = []

        grouped_logs = defaultdict(list)
        for log in log_list:
            grouped_logs[log.sample_ID].append(log)

        mp_context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=self.n_processes, mp_context=mp_context) as executor:
            futures = {}

            for sample_ID, logs in grouped_logs.items():
                for start in range(0, len(logs), self.batch_size):
                    end = min(start + self.batch_size, len(logs))
                    batch = logs[start:end]

                    future = executor.submit(iit_learnability_calculate_iit_reward.calculate_iit_reward_iit_calculator, config, batch)
                    futures[future] = (sample_ID, len(batch))

            # Collect and merge results in the main process
            with tqdm(total=len(log_list), desc=config.get_name()) as progress_bar:
                for future in as_completed(futures):
                    sample_ID, batch_size = futures[future]

                    try:
                        calculated_batch: list[iit_learnability_calculate_log_entity] = future.result()
                        result_list.extend(calculated_batch)
                    except Exception:
                        logging.exception(
                            f"Error processing "
                            f"sample_ID: {sample_ID}"
                        )
                        raise

                    finally:
                        progress_bar.update(batch_size)

        return result_list


    @staticmethod
    def calculate_iit_reward_iit_calculator(config: integrated_information_theory_config, batch: list[iit_learnability_log_entity]) -> list[iit_learnability_calculate_log_entity]:
        reduced_dim = config.get_reduced_dim()
        entity_list: list[iit_entity] = []
        # Step 1: Create IIT entities
        for log in batch:
            entity = iit_entity(key=log.ID)
            entity.set_promptID(log.sample_ID)
            entity.set_prompt(log.prompt)
            entity.set_completion(log.completion)
            entity.set_token_count(log.token_count)
            entity.set_reduced_dim(reduced_dim)

            if reduced_dim == 3:
                entity.set_completion_concatenated_embedding(log.iit_completion_embedding_3)
            elif reduced_dim == 4:
                entity.set_completion_concatenated_embedding(log.iit_completion_embedding_4)
            elif reduced_dim == 5:
                entity.set_completion_concatenated_embedding(log.iit_completion_embedding_5)

            if entity.has_concatenated_embedding():
                entity_list.append(entity)

        if not entity_list:
            return []

        # Step 2: Create an independent IIT calculator
        if isinstance(config, intrinsic_information_config):
            iit_calculator = intrinsic_information(config, verbose = False)
        elif isinstance(config, integrated_information_config):
            iit_calculator = integrated_information(config, verbose = False)
        else:
            raise TypeError(f"Unsupported config type: {type(config)}")

        # Step 3: Calculate IIT rewards
        entity_list = iit_calculator.calculate_iit_reward_prompt_list(entity_list, reduced_dim)
        entity_dict = defaultdict(list)
        for entity in entity_list:
            entity_dict[entity.key].append(entity)

        # Step 4: Create calculate log entities
        new_log_list: list[iit_learnability_calculate_log_entity] = []
        for log in batch:
            filtered_entity_list = entity_dict.get(log.ID, [])

            if len(filtered_entity_list) != 1:
                continue

            entity = filtered_entity_list[0]
            new_log = iit_learnability_calculate_log_entity()
            new_log.self_consistency_ID = log.ID
            new_log.sample_ID = log.sample_ID
            new_log.problem_id = log.problem_id
            new_log.split = log.split
            new_log.prompt = log.prompt
            new_log.target = log.target
            new_log.question = log.question
            new_log.completion = log.completion
            new_log.final_answer = log.final_answer
            new_log.compared_final_answer = log.compared_final_answer
            new_log.token_count = log.token_count
            new_log.accuracy = log.accuracy

            new_log.iit_reward_settings = config.get_name()
            new_log.iit_reward = entity.get_iit_reward()
            new_log.iit_reward_raw = entity.get_iit_reward_raw()
            new_log.iit_reward_raw_actual = entity.get_iit_reward_raw_actual()

            new_log_list.append(new_log)

        return new_log_list


    def get_iit_config_list(self) -> list[integrated_information_theory_config]:
        config_list: list[intrinsic_information_config] = []

        config = intrinsic_information_config()
        config.set_name("IIR_Some_Average_Dim5")
        config.set_adaptive_dim(False)
        config.set_calculation_type(ii_calculation_type_enum.SUM)
        config.set_reduced_dim(5)
        config.set_granularity(granularity_enum.TOKEN)
        config.set_tpm_creation_type(tpm_creation_type_enum.PROMPT)
        config.set_layer_type(iit_layer_type_enum.SOME)
        config.set_threashold_type(iit_threashold_type_enum.AVERAGE)
        config.set_last_layer_computation_type(last_layer_computation_type_enum.EXP)
        config.set_last_layer_computation_param(0.09)
        config_list.append(config)

        config = integrated_information_config()
        config.set_name("Phi_S_Some_Average_Dim4")
        config.set_adaptive_dim(False)
        config.set_phi_type(ii_phi_type_enum.SYSTEM_PHI)
        config.set_reduced_dim(4)
        config.set_granularity(granularity_enum.TOKEN)
        config.set_layer_type(iit_layer_type_enum.SOME)
        config.set_threashold_type(iit_threashold_type_enum.AVERAGE)
        config.set_tpm_creation_type(tpm_creation_type_enum.PROMPT)
        config.set_last_layer_computation_type(last_layer_computation_type_enum.EXP)
        config.set_last_layer_computation_param(0.09)
        config_list.append(config)

        config = integrated_information_config()
        config.set_name("Phi_Some_Average_Dim4")
        config.set_adaptive_dim(False)
        config.set_phi_type(ii_phi_type_enum.BIG_PHI)
        config.set_reduced_dim(4)
        config.set_granularity(granularity_enum.TOKEN)
        config.set_layer_type(iit_layer_type_enum.SOME)
        config.set_threashold_type(iit_threashold_type_enum.AVERAGE)
        config.set_tpm_creation_type(tpm_creation_type_enum.PROMPT)
        config.set_last_layer_computation_type(last_layer_computation_type_enum.EXP)
        config.set_last_layer_computation_param(0.09)
        config_list.append(config)
        
        config = intrinsic_information_config()
        config.set_name("IIR_Some_Average_Dim3")
        config.set_adaptive_dim(False)
        config.set_calculation_type(ii_calculation_type_enum.SUM)
        config.set_reduced_dim(3)
        config.set_granularity(granularity_enum.TOKEN)
        config.set_tpm_creation_type(tpm_creation_type_enum.PROMPT)
        config.set_layer_type(iit_layer_type_enum.SOME)
        config.set_threashold_type(iit_threashold_type_enum.AVERAGE)
        config.set_last_layer_computation_type(last_layer_computation_type_enum.EXP)
        config.set_last_layer_computation_param(0.09)
        config_list.append(config)

        config = intrinsic_information_config()
        config.set_name("IIR_Some_Average_Dim4")
        config.set_adaptive_dim(False)
        config.set_calculation_type(ii_calculation_type_enum.SUM)
        config.set_reduced_dim(4)
        config.set_granularity(granularity_enum.TOKEN)
        config.set_tpm_creation_type(tpm_creation_type_enum.PROMPT)
        config.set_layer_type(iit_layer_type_enum.SOME)
        config.set_threashold_type(iit_threashold_type_enum.AVERAGE)
        config.set_last_layer_computation_type(last_layer_computation_type_enum.EXP)
        config.set_last_layer_computation_param(0.09)
        config_list.append(config)

        config = intrinsic_information_config()
        config.set_name("IIR_Some_Median_Dim3")
        config.set_adaptive_dim(False)
        config.set_calculation_type(ii_calculation_type_enum.SUM)
        config.set_reduced_dim(3)
        config.set_granularity(granularity_enum.TOKEN)
        config.set_tpm_creation_type(tpm_creation_type_enum.PROMPT)
        config.set_layer_type(iit_layer_type_enum.SOME)
        config.set_threashold_type(iit_threashold_type_enum.MEDIAN)
        config.set_last_layer_computation_type(last_layer_computation_type_enum.EXP)
        config.set_last_layer_computation_param(0.09)
        config_list.append(config)

        config = intrinsic_information_config()
        config.set_name("IIR_Some_Median_Dim4")
        config.set_adaptive_dim(False)
        config.set_calculation_type(ii_calculation_type_enum.SUM)
        config.set_reduced_dim(4)
        config.set_granularity(granularity_enum.TOKEN)
        config.set_tpm_creation_type(tpm_creation_type_enum.PROMPT)
        config.set_layer_type(iit_layer_type_enum.SOME)
        config.set_threashold_type(iit_threashold_type_enum.MEDIAN)
        config.set_last_layer_computation_type(last_layer_computation_type_enum.EXP)
        config.set_last_layer_computation_param(0.09)
        config_list.append(config)

        config = integrated_information_config()
        config.set_name("Phi_Some_Average_Dim3")
        config.set_adaptive_dim(False)
        config.set_phi_type(ii_phi_type_enum.BIG_PHI)
        config.set_reduced_dim(3)
        config.set_granularity(granularity_enum.TOKEN)
        config.set_layer_type(iit_layer_type_enum.SOME)
        config.set_threashold_type(iit_threashold_type_enum.AVERAGE)
        config.set_tpm_creation_type(tpm_creation_type_enum.PROMPT)
        config.set_last_layer_computation_type(last_layer_computation_type_enum.EXP)
        config.set_last_layer_computation_param(0.09)
        config_list.append(config)
        
        config = integrated_information_config()
        config.set_name("Phi_Some_Median_Dim3")
        config.set_adaptive_dim(False)
        config.set_phi_type(ii_phi_type_enum.BIG_PHI)
        config.set_reduced_dim(3)
        config.set_granularity(granularity_enum.TOKEN)
        config.set_layer_type(iit_layer_type_enum.SOME)
        config.set_threashold_type(iit_threashold_type_enum.MEDIAN)
        config.set_tpm_creation_type(tpm_creation_type_enum.PROMPT)
        config.set_last_layer_computation_type(last_layer_computation_type_enum.EXP)
        config.set_last_layer_computation_param(0.09)
        config_list.append(config)
        
        config = integrated_information_config()
        config.set_name("Phi_Some_Median_Dim4")
        config.set_adaptive_dim(False)
        config.set_phi_type(ii_phi_type_enum.BIG_PHI)
        config.set_reduced_dim(4)
        config.set_granularity(granularity_enum.TOKEN)
        config.set_layer_type(iit_layer_type_enum.SOME)
        config.set_threashold_type(iit_threashold_type_enum.MEDIAN)
        config.set_tpm_creation_type(tpm_creation_type_enum.PROMPT)
        config.set_last_layer_computation_type(last_layer_computation_type_enum.EXP)
        config.set_last_layer_computation_param(0.09)
        config_list.append(config)
        
        return config_list

    def print_groups_statistics(self, run_number: int) -> None:
        logger = self.create_logger(run_number)
        df = pd.read_csv(logger.get_log_file_name())
        
        min_records = 100

        # 1. Calculate the number of records in each group
        grouped_df = (
            df.groupby(["IIT_Reward_Settings", "Sample_ID"])
            .size()
            .reset_index(name="Record_Count")
        )

        # 2. Keep groups with at least min_records records
        filtered_df = grouped_df[
            grouped_df["Record_Count"] >= min_records
        ].copy()

        # 3. Count unique Sample_IDs for each IIT_Reward_Settings
        result_df = (
            filtered_df.groupby("IIT_Reward_Settings")["Sample_ID"]
            .nunique()
            .reset_index(name="Sample_Count")
        )

        print(result_df.to_string(index=False))

    @abstractmethod
    def create_logger_self_consistency(self, run_number: int) -> iit_learnability_logger:
        pass

    @abstractmethod
    def create_logger(self, run_number: int) -> iit_learnability_calculate_logger:
        pass