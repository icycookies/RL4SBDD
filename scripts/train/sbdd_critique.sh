export CUDA_VISIBLE_DEVICES=0

python trainers/train_critique_sbdd.py \
--num_gpus 1 \
--empty_folder