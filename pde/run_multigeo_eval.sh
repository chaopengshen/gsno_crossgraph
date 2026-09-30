#!/bin/bash
#SBATCH --job-name=multigeo_eval
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=120GB
#SBATCH -C v100s --gpus=1
#SBATCH --time=04:00:00
#SBATCH --exclude=p-mc-3471
#SBATCH --output=%x_%j.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
# 7 geometries never seen by ANY of f5g/f6g/f7g/f9g
python -u eval_multigeo.py --data-dir NSE_data_15g   --test-geos triangular_with_a_notch_inc,T_beam,cross,wavy_circle,porous_media_circles_gmsh,star_shape_7_heads,triangle_with_inverted_triangle_hole   --ckpts ckpts_f5g/SepFNO_ep200.pt:5g,ckpts_f6g/SepFNO_ep200.pt:6g,ckpts_f7g/SepFNO_ep200.pt:7g,ckpts_f9g/SepFNO_ep200.pt:9g   --out multigeo_fseries.json
echo MULTIGEO_EVAL_DONE
