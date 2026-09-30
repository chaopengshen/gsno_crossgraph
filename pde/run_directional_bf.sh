#!/bin/bash
#SBATCH --job-name=dir_bf
#SBATCH --partition=mgc-open
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=32GB --gpus=1
#SBATCH --time=24:00:00
#SBATCH --output=dir_bf_%j.out
#SBATCH --exclude=p-mc-3471

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env

cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
python -u pde_fno_model.py     --data-dir NSE_data_qp     --hidden 96 --cheb-order 6     --no-position     --rotation-aug --bf-dropout 0.3     --omega-scale 0.2 --omega-noise 0.05     --epochs 300     --ckpt-dir ckpts_dir_bf
