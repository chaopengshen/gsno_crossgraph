#!/bin/bash
#SBATCH --job-name=15g_ddp4
#SBATCH --output=%x_%j.out
#SBATCH --time=18:00:00
#SBATCH --partition=standard
#SBATCH --account=cxs1024_cr_default
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:2
#SBATCH --mem=200GB

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

head_node=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
head_node_ip=$(srun --nodes=1 --ntasks=1 -w $head_node hostname --ip-address)
echo "Master: $head_node ($head_node_ip)"
echo "Nodes: $SLURM_JOB_NODELIST"
nvidia-smi -L

srun torchrun   --nnodes=2 --nproc-per-node=2   --rdzv-id=$SLURM_JOBID --rdzv-backend=c10d   --rdzv-endpoint=$head_node_ip:29500   pde_fno_model_ddp.py --ddp --only-model SepFNO   --data-dir NSE_data_15g --epochs 200 --batch-size 4   --hidden 96 --n-layers 4 --n-spatial 2 --lr 1e-3   --t-window 20 --t-start 20 --cheb-order 6   --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05   --test-geo triangular_with_a_notch_inc   --ckpt-dir ckpts_15g_ddp4
