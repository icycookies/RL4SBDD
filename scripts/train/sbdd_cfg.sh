export CUDA_VISIBLE_DEVICES=0

python trainers/train_bfn_sft.py \
--config ./configs/train/molcraft_cfg.yaml \
--num_gpus 1 \
--empty_folder