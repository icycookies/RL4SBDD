# RL4SBDD
This is the code implementation for the paper "Aligning Denoising Generative Models with Reinforcement Learning for Structure-based Drug Design".

### Installation
The code is developed based on the open-sourced project [OpenBioMed](https://github.com/PharMolix/OpenBioMed). Please follow the installation instructions in the OpenBioMed repository to set up the environment.

### Data Preparation
The processed CrossDocked2020 dataset can be downloaded [here](https://figshare.com/articles/dataset/crossdocked_pocket10_with_protein_tar_gz/25878871). Unzip the file and place the `crossdocked_pocket10_with_protein` in the `data` folder. Download the `split_by_name.pt` [here](https://drive.google.com/drive/folders/1CzwxmTpjbrt83z_wBzcQncq84OVDPurM) and 'test_set.zip' [here](https://drive.google.com/drive/folders/1j21cc7-97TedKh_El5E34yI8o5ckI7eK) and place them in the `data` folder.

### Sampling and Evaluation
Place `molcraft.ckpt` (reference), `policy.ckpt`, and `value.ckpt` in the local `checkpoints/` directory. The checkpoint can be downloaded [here](https://cloud.tsinghua.edu.cn/d/03fcc2754dd44db9be84/). In the mixed sampler configuration, `cfg_guide_weight` is the coefficient 1 + w in the paper, so 1.2 corresponds to w = 0.2. To run the sampling and evaluation, you can use the following commands:

```bash
bash scripts/sample/rl4sbdd-m.sh # Sampling with 10 molecules per pocket
bash scripts/sample/rl4sbdd-m_repeated.sh # Sampling with 100 samples per pocket
```

### Training
For the initialization of the policy and value models, you should first process the training set with the following command:
```bash
python data_preparation/process_csd.py
```
You should set the `train_cutoff` and `val_cutoff` in the `configs/train/molcraft_cfg.yaml` and `configs/train/critique_sbdd.yaml` to 99800 and 99900, respectively. Then, run the following commands:
```bash
bash scripts/train/sbdd_critique.sh
bash scripts/train/sbdd_cfg.sh
```
The checkpoints of the policy and value models will be saved in the `lightning_logs` folder.

For the iterative RL, we provide the following script for parallel sampling on the training set:
```bash
bash scripts/run_train_sampling_dist.sh
```
For each iteration, you will need to set the `model_ckpt_path` in the command arguments within the bash script to the checkpoints of the policy model after the previous iteration, and set the `value_model_ckpt` in `configs/sample/Mixed_CG_CFG.yaml` to the checkpoints of the value model after the previous iteration.

Then, you need to run the following commands to perform filtering, post-processing, and compute the reward for the sampled molecules:
```bash
python data_preparation/merge_filter_data.py
python data_preparation/compute_train_reward.py
python data_preparation/postprocess_train.py
```
The final program will give the train cutoff and val cutoff, and you should set the `train_cutoff` and `val_cutoff` in the `configs/train/molcraft_cfg.yaml` and `configs/train/critique_sbdd.yaml` for the next iteration of training.

NOTE: The experiments are conducted on NVIDIA A800 GPUs with 80GB memory. If you encounter out of memory errors, you can reduce the batch size in the configs.
