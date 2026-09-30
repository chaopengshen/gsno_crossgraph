#!/bin/bash
# Submit PDE leave-one-out experiments + seed runs for SepFNO
# Run from ICDS: bash jobs/submit_pde_loo.sh
# Or from local: scp this to ICDS and run there

set -e

WORK=/storage/group/cxs1024/default/cxs1024/pde_crossgraph
JOBDIR=$WORK/loo_jobs
mkdir -p "$JOBDIR"

# 5 geometries in sorted order (matching ls nse_*.pt | sort)
GEOS=(
    "ellipse_triangle_hole"
    "meshrectangle_triangle_hole"
    "rectangle_triangle_circle_holes"
    "six_petal_flower_circular_hole"
    "triangular_with_a_notch_inc"
)

# Common flags (best config)
COMMON="--data-dir NSE_data_qp --batch-size 4 --hidden 96 --n-layers 4 --n-spatial 2 --lr 1e-3 --t-window 20 --t-start 20 --no-global-channel --no-position --cheb-order 6 --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05 --epochs 200"

# Function to create and submit a job
submit_job() {
    local JOB_NAME=$1
    local TEST_GEO=$2
    local TRAIN_GEOS=$3
    local SEED=$4
    local SCRIPT_PATH="$JOBDIR/${JOB_NAME}.sh"

    cat > "$SCRIPT_PATH" << 'HEADER'
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --gpus=1
#SBATCH --time=8:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --exclude=p-mc-3471
HEADER

    cat >> "$SCRIPT_PATH" << EOF
#SBATCH --job-name=${JOB_NAME}
#SBATCH --output=${JOBDIR}/%x_%j.out

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd ${WORK}

echo "Job: ${JOB_NAME}"
echo "Test geo: ${TEST_GEO}"
echo "Train geos: ${TRAIN_GEOS}"
echo "Seed: ${SEED}"
echo "Start: \$(date)"

python pde_fno_model.py ${COMMON} \\
    --test-geo ${TEST_GEO} \\
    --train-geos ${TRAIN_GEOS} \\
    --seed ${SEED} \\
    --ckpt-dir ckpts_loo/${JOB_NAME}

echo "Complete: \$(date)"
EOF

    chmod +x "$SCRIPT_PATH"
    JOB_ID=$(sbatch "$SCRIPT_PATH" | awk '{print $NF}')
    echo "  Submitted $JOB_NAME -> Job ID: $JOB_ID"
}

echo "=== Leave-One-Out experiments (5 splits) ==="

for i in 0 1 2 3 4; do
    TEST_GEO="${GEOS[$i]}"
    TRAIN_LIST=""
    for j in 0 1 2 3 4; do
        if [ "$j" -ne "$i" ]; then
            if [ -n "$TRAIN_LIST" ]; then
                TRAIN_LIST="${TRAIN_LIST},${GEOS[$j]}"
            else
                TRAIN_LIST="${GEOS[$j]}"
            fi
        fi
    done
    submit_job "loo_geo${i}" "$TEST_GEO" "$TRAIN_LIST" 0
done

echo ""
echo "=== Seed runs (hold out geo 4 = triangular_with_a_notch_inc) ==="

TRAIN_4="ellipse_triangle_hole,meshrectangle_triangle_hole,rectangle_triangle_circle_holes,six_petal_flower_circular_hole"
submit_job "seed42_geo4" "triangular_with_a_notch_inc" "$TRAIN_4" 42
submit_job "seed123_geo4" "triangular_with_a_notch_inc" "$TRAIN_4" 123

echo ""
echo "All 7 jobs submitted."
