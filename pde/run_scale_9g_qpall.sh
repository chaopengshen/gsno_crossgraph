#!/bin/bash
#SBATCH --job-name=scale_7g
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=32GB --gpus=1
#SBATCH --time=8:00:00
#SBATCH --output=scale_7g_%j.out
#SBATCH --exclude=p-mc-3471
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
python -u pde_fno_model.py     --data-dir NSE_data_qp_all     --train-geos 0,1,2,3,4,5,6,7,8     --test-geo 12     --hidden 96 --cheb-order 6     --no-position     --rotation-aug --bf-dropout 0.3     --omega-scale 0.2 --omega-noise 0.05     --epochs 200     --ckpt-dir ckpts_scale_9g_qpall     --only-model SepFNO
