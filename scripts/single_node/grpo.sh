# 1 GPU
CUDA_VISIBLE_DEVICES=1 accelerate launch --config_file scripts/accelerate_configs/multi_gpu.yaml --num_processes=1 --main_process_port 29501 scripts/train_sd3.py --config config/grpo.py:general_ocr_sd3_1gpu
# 4 GPU
# accelerate launch --config_file scripts/accelerate_configs/multi_gpu.yaml --num_processes=4 --main_process_port 29501 scripts/train_sd3.py --config config/grpo.py:general_ocr_sd3_4gpu

CUDA_VISIBLE_DEVICES=1 python -u -m paddle.distributed.launch --gpus "1" scripts/train_sd3.py --config config/grpo.py:general_ocr_sd3_1gpu
CUDA_VISIBLE_DEVICES=1 python scripts/train_sd3.py --config config/grpo.py:general_ocr_sd3_1gpu