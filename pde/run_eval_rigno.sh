#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --exclude=p-mc-3471
#SBATCH --job-name=rigno_eval
#SBATCH --output=%x_%j.out
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/pde_crossgraph/conda_env/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/pde_crossgraph
python eval_rigno_l1.py --device cuda
