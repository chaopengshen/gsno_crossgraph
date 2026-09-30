#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --exclude=p-mc-3471
#SBATCH --job-name=rigno_sepfno
#SBATCH --output=%x_%j.out

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env

# Unbuffered stdout so progress is visible in --output even on a long run.
export PYTHONUNBUFFERED=1

cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

# Usage: edit DATASETS / EPOCHS below, then `sbatch run_rigno.sh`.
DATASETS=${DATASETS:-Heat-L-Sines}
MODELS=${MODELS:-SepFNO}
EPOCHS=${EPOCHS:-200}
TWIN=${TWIN:-10}
BS=${BS:-4}
HIDDEN=${HIDDEN:-64}

python train_rigno.py \
    --data-dir /storage/group/cxs1024/default/cxs1024/pde_crossgraph/rigno \
    --datasets "$DATASETS" \
    --models   "$MODELS" \
    --epochs   "$EPOCHS" \
    --t-window "$TWIN" \
    --batch-size "$BS" \
    --hidden   "$HIDDEN" \
    --out-dir rigno_runs $EXTRA
