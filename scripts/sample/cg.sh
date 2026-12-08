export CUDA_VISIBLE_DEVICES=0

python inference_sbdd.py \
    --model_ckpt_path ./checkpoints/molcraft.ckpt \
    --sample_cfg_path ./configs/sample/GradientGuidance.yaml \
    --reward_cfg_path ./configs/reward/weighted_success.yaml \
    --num_samples 10 \
    --sample_prior \
    --version 0