export CUDA_VISIBLE_DEVICES=0
python inference_sbdd.py \
    --model molcraft_cfg \
    --model_ckpt_path ./lightning_logs/[Your Checkpoint] \
    --sample_cfg_path ./configs/sample/Mixed_CG_CFG.yaml \
    --reward_cfg_path ./configs/reward/weighted_success.yaml \
    --num_samples 2 \
    --sample_prior \
    --mode train \
    --version 0 > logs/data_preparation/train_sampling_ver2_0.log 2>&1 &

export CUDA_VISIBLE_DEVICES=1
python inference_sbdd.py \
    --model molcraft_cfg \
    --model_ckpt_path ./lightning_logs/[Your Checkpoint] \
    --sample_cfg_path ./configs/sample/Mixed_CG_CFG.yaml \
    --reward_cfg_path ./configs/reward/weighted_success.yaml \
    --num_samples 2 \
    --sample_prior \
    --mode train \
    --version 1 > logs/data_preparation/train_sampling_ver2_1.log 2>&1 &

export CUDA_VISIBLE_DEVICES=2
python inference_sbdd.py \
    --model molcraft_cfg \
    --model_ckpt_path ./lightning_logs/[Your Checkpoint] \
    --sample_cfg_path ./configs/sample/Mixed_CG_CFG.yaml \
    --reward_cfg_path ./configs/reward/weighted_success.yaml \
    --num_samples 2 \
    --sample_prior \
    --mode train \
    --version 2 > logs/data_preparation/train_sampling_ver2_2.log 2>&1 &

export CUDA_VISIBLE_DEVICES=3
python inference_sbdd.py \
    --model molcraft_cfg \
    --model_ckpt_path ./lightning_logs/[Your Checkpoint] \
    --sample_cfg_path ./configs/sample/Mixed_CG_CFG.yaml \
    --reward_cfg_path ./configs/reward/weighted_success.yaml \
    --num_samples 2 \
    --sample_prior \
    --mode train \
    --version 3 > logs/data_preparation/train_sampling_ver2_3.log 2>&1 &