#!/bin/bash
#SBATCH --job-name=eval12g_interim
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=120GB
#SBATCH -C v100s --gpus=1
#SBATCH --time=02:00:00
#SBATCH --exclude=p-mc-3471
#SBATCH --output=%x_%j.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
# highest common epoch between 12g (still training) and the f-series
for E in 150 100 50; do
  if [ -f ckpts_12g_cv/SepFNO_ep$E.pt ] && [ -f ckpts_f5g/SepFNO_ep$E.pt ]; then EP=$E; break; fi
done
echo "comparing all models at epoch $EP"
# only 4 geometries are held out for 12g (it trains on porous/star7/tri_inv)
python -u eval_multigeo.py --data-dir NSE_data_15g   --test-geos triangular_with_a_notch_inc,T_beam,cross,wavy_circle   --ckpts ckpts_f5g/SepFNO_ep$EP.pt:5g,ckpts_f6g/SepFNO_ep$EP.pt:6g,ckpts_f7g/SepFNO_ep$EP.pt:7g,ckpts_f9g/SepFNO_ep$EP.pt:9g,ckpts_12g_cv/SepFNO_ep$EP.pt:12g   --out multigeo_interim_ep$EP.json
echo INTERIM_EVAL_DONE
