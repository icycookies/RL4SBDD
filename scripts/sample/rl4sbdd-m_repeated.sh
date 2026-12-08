export CUDA_VISIBLE_DEVICES=0

python inference_sbdd_multiple.py \
    --model molcraft_cfg \
    --model_ckpt_path ./checkpoints/policy.ckpt \
    --sample_cfg_path ./configs/sample/Mixed_CG_CFG.yaml \
    --reward_cfg_path ./configs/reward/weighted_success.yaml \
    --num_samples 10 \
    --num_rounds 10 \
    --sample_mode prior \
    --version 0