# 8 GPU
CUDA_VISIBLE_DEVICES=1,3,4 accelerate launch --config_file scripts/accelerate_configs/deepspeed_zero1.yaml --num_processes=3 --main_process_port 29502 scripts/train_flux.py --config config/grpo.py:pickscore_flux_8gpu


CUDA_VISIBLE_DEVICES=1,3,4 accelerate launch --config_file scripts/accelerate_configs/deepspeed_zero1.yaml --num_processes=3 --main_process_port 29502 scripts/train_flux_origin.py --config config/grpo.py:pickscore_flux_8gpu
