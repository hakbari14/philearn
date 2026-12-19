from src.integrated_information_theory.intrinsic_information import intrinsic_information
from src.integrated_information_theory.config.intrinsic_information_config import intrinsic_information_config
from src.utils.enums_class import training_type_enum, ii_calculation_type_enum, iit_layer_type_enum, tpm_creation_type_enum, last_layer_computation_type_enum, iit_threashold_type_enum, granularity_enum
from src.training.grpo_trainer import grpo_trainer
from src.training.logger.training_logger import training_logger
from src.datasets.math.open_thoughts.open_thoughts_dataset import open_thoughts_dataset
from src.datasets.dataset_config import dataset_config
from src.training.training_config import training_config
from trl import GRPOConfig, ModelConfig
from src.utils.utility import my_utils

class grpo_trainer_iir_acc_balanced_llama_3_1_8b_Instruct(grpo_trainer): 

    def __init__(self):
        config = training_config(
            model_name="meta-llama/Llama-3.1-8B-Instruct",
            training_type = training_type_enum.IIT, 
            coefficient_accuracy_reward = 0.5,
        )
        
        super().__init__(config)

    def get_dataset(self) -> open_thoughts_dataset:
        if self.dataset is None:
            config = dataset_config(self.config.model_name)
            config.set_max_test_dataset_size(160)
            self.dataset = open_thoughts_dataset(config)
        return self.dataset

    def get_model_config(self):
        if self.model_config is None:
            self.model_config = ModelConfig(
                model_name_or_path = my_utils.refine_modelname(self.config.model_name),
                attn_implementation="flash_attention_2",
                use_peft=True,
                lora_r=4096,
                lora_alpha=2048,
                load_in_4bit=True,
            )
        return self.model_config

    def get_training_args(self):
        if self.training_args is None:
            self.training_args = GRPOConfig(
                output_dir="live_logs/iir_acc_balanced_llama_3_1_8b_Instruct",
                learning_rate=1e-6,
                lr_scheduler_type="cosine",
                logging_steps=10,
                max_steps=800,

                per_device_train_batch_size=2,      
                per_device_eval_batch_size=2,
                gradient_accumulation_steps=1,
                num_generations=4,                      
                num_generations_eval=4,                      
                gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
                bf16=True,

                use_vllm=True,
                vllm_mode="server",
                vllm_server_host="localhost",
                vllm_server_port=8000,                

                max_completion_length=5000, 
                beta=0.001,

                seed=42, 
                data_seed=42, 
                
                report_to=['tensorboard'],
                logging_dir='live_logs/iir_acc_balanced_llama_3_1_8b_Instruct/tb_logs',  
                eval_strategy="steps",  
                eval_steps=50,
                save_steps=50
            )

        return self.training_args
    
    def get_iit_calculator(self):
        if self.iit_calculator is None:
            config = intrinsic_information_config()
            config.name = 'iir_acc_balanced'
            config.calculation_type = ii_calculation_type_enum.SUM
            config.adaptive_dim = False
            config.reduced_dimension = 5
            config.tpm_creation_type = tpm_creation_type_enum.PROMPT
            config.layer_type = iit_layer_type_enum.SOME
            config.threashold_type = iit_threashold_type_enum.AVERAGE
            config.last_layer_computation_type = last_layer_computation_type_enum.EXP
            config.last_layer_computation_param = 0.8
            config.granularity = granularity_enum.TOKEN
            self.iit_calculator = intrinsic_information(config)

        return self.iit_calculator

    def get_logger(self):
        if self.logger is None:
            self.logger = training_logger(filename = 'live_logs/iir_acc_balanced_llama_3_1_8b_Instruct/iir_acc_balanced_llama_3_1_8b_Instruct.csv')
        return self.logger


t = grpo_trainer_iir_acc_balanced_llama_3_1_8b_Instruct()
t.train()
