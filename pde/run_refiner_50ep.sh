#!/bin/bash
#SBATCH --job-name=ref_50ep
#SBATCH --output=%x_%j.out
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48GB
#SBATCH --time=4:00:00

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

nvidia-smi -L

python pde_fno_model_amp.py --only-model SepFNO \
    --data-dir Schmocker_std_high --epochs 50 --batch-size 4 \
    --hidden 128 --n-layers 6 --n-spatial 2 --lr 1e-3 \
    --t-window 20 --t-start 20 \
    --use-refiner --num-refinement-steps 3 \
    --ckpt-dir ckpts_refiner_50ep
