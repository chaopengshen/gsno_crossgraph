#!/bin/bash
#SBATCH --job-name=sep11g_var
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=120GB
#SBATCH -C v100s --gpus=1
#SBATCH --time=18:00:00
#SBATCH --exclude=p-mc-3471
#SBATCH --output=%x_%j.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
# $VARIANT (A|B) and $CKPTDIR come from --export
echo "variant=$VARIANT ckptdir=$CKPTDIR"
echo "train geos: $TRAIN"
RESUME=""
if [ -d "$CKPTDIR" ]; then
  L=$(ls $CKPTDIR/SepFNO_ep*.pt 2>/dev/null | sed 's/.*ep\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
  [ -n "$L" ] && RESUME="--resume $L" && echo "resuming from $L"
fi
python -u pde_fno_model.py --only-model SepFNO   --data-dir NSE_data_15g --train-geos "$TRAIN"   --test-geo triangular_with_a_notch_inc   --epochs 200 --batch-size 4 --hidden 96 --n-layers 4 --n-spatial 2 --lr 1e-3   --t-window 20 --t-start 20 --cheb-order 6 --no-position   --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05   --ckpt-dir $CKPTDIR $RESUME
echo SEP11G_${VARIANT}_DONE
