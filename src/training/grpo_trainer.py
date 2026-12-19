from trl import GRPOTrainer, get_peft_config
from abc import ABC, abstractmethod
from src.training.training_config import training_config
from src.training.logger.training_log_entity import training_log_entity
from src.training.logger.training_logger import training_logger
from src.integrated_information_theory.integrated_information_theory import integrated_information_theory
from src.integrated_information_theory.entity.iit_entity import iit_entity
from src.utils.enums_class import training_type_enum
from src.utils.llm_representation import llm_representation
from src.utils.utility import my_utils
import torch
import gc 
import numpy as np 


class grpo_trainer(ABC): 

    def __init__(self, config: training_config) -> None:
        self.config = config
        self.config.validate()
        self.representation = llm_representation()
        self.dataset = None
        self.model_config = None
        self.training_args = None
        self.trainer = None
        self.logger = None
        self.config.model_name = my_utils.refine_modelname(self.config.model_name)
        self.iit_calculator = None
    
    def train(self):
        trainer = self.get_trainer()
        trainer.model.config.use_cache = False
        trainer.train()

    def get_trainer(self):
        if self.trainer is None:
            train_dataset, eval_dataset = self.get_dataset().preprocess_dataset()
            model_config = self.get_model_config()
            
            self.trainer = GRPOTrainer(
                model = self.config.model_name,
                reward_funcs = self.get_reward_funcs(),
                args = self.get_training_args(),
                train_dataset = train_dataset,
                eval_dataset = eval_dataset,
                peft_config = get_peft_config(model_config),
            )
            
        self.trainer.model.print_trainable_parameters() 
        return self.trainer

    def get_reward_funcs(self):
        if training_type_enum.IIT == self.config.training_type:
            return [self.accuracy_reward, self.calculate_iit_reward]
        elif training_type_enum.BASELINE == self.config.training_type:
            return [self.accuracy_reward]
        else:
            return []

    @torch.inference_mode()
    def calculate_iit_reward(self, completions, target=None, tokenizer=None, log_metric=None, **kwargs):
        prompts = kwargs.get("prompts") or kwargs.get("prompt") or kwargs.get("inputs")
        split_list = kwargs.get("split")     # list[str], e.g. "train"/"eval"
        sample_ids = kwargs.get("sample_id") # list[int]
        problem_ids = kwargs.get("problem_id", None)
        trainer_state = kwargs.get("trainer_state", None)

        trainer = self.get_trainer()
        model = trainer.model
        tokenizer = trainer.processing_class
        
        rewards = []
        result_list: list[iit_entity] = []
        for i, (prompt, completion) in enumerate(zip(prompts, completions)):
            prompt = prompts[i]
            sample_ID = sample_ids[i]
            entity = iit_entity(key=i)
            entity.set_promptID(sample_ID)
            entity.set_prompt(prompt)
            entity.set_completion(completion)

            if len(completion.split()) == 0:
                result_list.append(entity)
                continue

            try:
                refine_prompt = self.representation.clean_prompt_for_phi(prompt)
                prompt_emb, _, _ = self.representation.extract_representation(refine_prompt, model, tokenizer, self.get_iit_calculator().config.layer_type)
                entity.set_prompt_embedding(prompt_emb)
                completion_emb, completion_loss, _ = self.representation.extract_representation(completion, model, tokenizer, self.get_iit_calculator().config.layer_type)
                entity.set_completion_loss(completion_loss)
                entity.set_completion_embedding_and_shape(completion_emb)
                entity.add_token_list(tokenizer, completion, completion_emb)
                result_list.append(entity)

                gc.collect()
                torch.cuda.empty_cache()
            except Exception as e:
                result_list.append(entity)
                print(f"[WARN] calculate_iit_reward[create iit_entity]: {e}")
        
        calcutable_list: list[iit_entity] = list(filter(lambda x: x.is_calcutable() , result_list))
        calculated_list = self.get_iit_calculator().calculate(calcutable_list)
        
        for x in result_list:
            try:
                i = x.key
                sample_ID = str(x.promptID)
                prompt = x.prompt
                completion = x.completion
                
                log : training_log_entity = self.find_log_accuracy(sample_ID, completion)
                if log is None: continue
                
                log.completion_embedding_shape = str(x.completion_embedding_shape) if x.completion_embedding_shape is not None else None
                log.completion_loss = x.completion_loss if x.completion_loss is not None else None

                calculated_entity_list: list[iit_entity] = list(filter(lambda r: r.key == x.key , calculated_list))
                if calculated_entity_list is not None and len(calculated_entity_list) == 1:
                    calculated_entity = calculated_entity_list[0]
                    log.iit_reward_raw = calculated_entity.iit_reward_raw
                    log.iit_reward = calculated_entity.iit_reward
                    log.iit_reward_after_coefficient = log.iit_reward * (1.0 - self.config.coefficient_accuracy_reward)

                rewards.append(log.iit_reward_after_coefficient)
            except Exception as e:
                rewards.append(0.0)
                print(f"[Error] calculate_iit_reward[create log]: {e}")
        
        self.add_iit_log_metrics(log_metric)
        self.get_logger().write_to_log_file()
        return rewards

    def accuracy_reward(self, completions, target, log_metric=None, **kwargs):
        rewards = []
        split_list = kwargs.get("split")     
        sample_ids = kwargs.get("sample_id") 
        problem_ids = kwargs.get("problem_id", None)
        prompts = kwargs.get("prompts") or kwargs.get("prompt") or kwargs.get("inputs")
        questions = kwargs.get("question")     
        trainer_state = kwargs.get("trainer_state", None)
        trainer_global_step = trainer_state.global_step

        trainer = self.get_trainer()
        tokenizer = trainer.processing_class

        log_list: list[training_log_entity] = self.get_log_list(trainer_global_step, split_list, sample_ids, problem_ids, questions, prompts, completions, target)
        for log in log_list: 
            log.token_count = len(tokenizer.encode(log.completion, add_special_tokens=False))
            rewards.append(log.accuracy_reward_after_coefficient)

        if log_metric is not None:
            accuracy_list = [log.accuracy_reward for log in log_list]            
            log_metric("step_accuracy_reward", float(np.mean(accuracy_list)))

        self.get_logger().add_buffer(log_list)
        if training_type_enum.ACCURACY_REWARD == self.config.training_type:
            self.get_logger().write_to_log_file()

        return rewards

    def get_log_list(self, trainer_global_step, split_list, sample_ids, problem_ids, questions, prompts, completions, target) -> list[training_log_entity]:
        log_list: list[training_log_entity] = []
        for i, (completion, gt, question) in enumerate(zip(completions, target, questions)):
            split = split_list[i]
            sample_ID = sample_ids[i]
            problem_id = problem_ids[i] if problem_ids is not None else None
            prompt = prompts[i]

            log = training_log_entity()
            log.ID = f'{sample_ID}_{i}_{trainer_global_step}' 
            log.sample_ID = str(sample_ID)
            log.problem_id = str(problem_id)
            log.split = split
            log.trainer_global_step = str(trainer_global_step)
            log.question = question
            log.prompt = prompt
            log.target = gt
            log.completion = completion
            try:
                answer, target_answer_equal, compared_final_answer = self.get_dataset().extract_and_verify_final_answer(prompt, completion, gt)
                if answer is None:
                    acc_reward = 0.0
                    log.accuracy = False
                else:
                    acc_reward = 1.0 if target_answer_equal else 0.0
                    log.accuracy = target_answer_equal

                log.final_answer = answer
                log.compared_final_answer = compared_final_answer
                log.accuracy_reward = acc_reward
                log.accuracy_reward_after_coefficient = log.accuracy_reward * self.config.coefficient_accuracy_reward
            except Exception:
                log.accuracy = False
                log.accuracy_reward = 0.0
                log.accuracy_reward_after_coefficient = 0.0
                
            log_list.append(log)
        
        return log_list
    
    def add_iit_log_metrics(self, log_metric) -> None:
        log_list: list[training_log_entity] = self.get_logger().get_buffer()
        if log_metric is None:
            return 
        
        iit_reward_raw_list = [log.iit_reward_raw for log in log_list if log.iit_reward_raw is not None]
        step_iit_reward_raw = float(np.mean(iit_reward_raw_list)) if len(iit_reward_raw_list) > 0 else 0.0
        log_metric("step_iit_reward_raw", step_iit_reward_raw)

        iit_reward_list = [log.iit_reward for log in log_list if log.iit_reward is not None]
        step_iit_reward = float(np.mean(iit_reward_list)) if len(iit_reward_list) > 0 else 0.0
        log_metric("step_iit_reward", step_iit_reward)
        
    def find_log_accuracy(self, sample_ID: str, completion: str) -> training_log_entity:
        for log in self.get_logger().get_buffer():
            if log.completion == completion and log.sample_ID == sample_ID:
                return log
        return None
        
    @abstractmethod
    def get_iit_calculator(self) -> integrated_information_theory:
        pass

    @abstractmethod
    def get_dataset(self):
        pass

    @abstractmethod
    def get_model_config(self):
        pass

    @abstractmethod
    def get_training_args(self):
        pass

    @abstractmethod
    def get_logger(self) -> training_logger :
        pass




    