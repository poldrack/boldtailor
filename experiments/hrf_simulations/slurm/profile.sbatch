#!/bin/bash
# Calibrate one ROI and time a spread-out sample of expanded cases before
# sizing run_shards.sbatch. Fits every 800th case of the expanded grid
# (~15 datasets across mechanisms, blocks and sessions) into a separate
# profiling output, then builds its report. The calibration is the one the
# full run reuses.
#
#   sbatch experiments/hrf_simulations/slurm/profile.sbatch [roi] [tag]
#
# Afterwards: seff <jobid>, and the per-case seconds in the report's scores.
#
#SBATCH --job-name=hrf-profile
#SBATCH --partition=russpold,normal
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --constraint=CPU_GEN:SKX|CPU_GEN:SIE
#SBATCH --chdir=/scratch/users/russpold/boldtailor
#SBATCH --output=/scratch/users/russpold/boldtailor/experiments/hrf_simulations/slurm/logs/%x-%j.out

set -euo pipefail

ROI=${1:-lateraloccipital}
TAG=${2:-h5-$ROI-cv-v1}
BUNDLE=/oak/stanford/groups/russpold/data/NSD/nsd_three_rois.h5
SIM=experiments/hrf_simulations

ml python/3.12.1 uv/0.10.8

export UV_CACHE_DIR=$SCRATCH/uv_cache
export TMPDIR=$L_SCRATCH_JOB
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "=== $(date '+%F %T') $ROI calibration ($TAG) on $(hostname)"
uv run --frozen make -f $SIM/Makefile calibrate \
    UV_RUN="uv run --frozen" BUNDLE="$BUNDLE" ROI="$ROI" \
    CALIBRATION=$SIM/calibration/$TAG
echo "=== $(date '+%F %T') profiling sample"
uv run --frozen python $SIM/slurm/shard.py 0 800 run \
    --calibration $SIM/calibration/$TAG \
    --output $SIM/outputs/$TAG-profile \
    --bids-root /Volumes/extdata1/NSD/BIDS \
    --subject sub-07 \
    --roi "$ROI" \
    --mask "$PWD/experiments/hrf_estimation/pilot_inputs/sub-07_space-fsLR_den-32k_desc-fusiform_mask.npz" \
    --bundle "$BUNDLE" \
    --stage expanded \
    --n-jobs 15
uv run --frozen python -m experiments.hrf_simulations.cli report \
    --input $SIM/outputs/$TAG-profile --output $SIM/reports/$TAG-profile
echo "=== $(date '+%F %T') done"
