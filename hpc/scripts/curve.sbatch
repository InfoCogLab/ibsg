#!/bin/sh

#SBATCH --account=torch_pr_734_general


## ---------------------------- ARRAY CONFIGS ----------------------------------
#SBATCH --job-name=ibsg_curve   ## name of the job.
# Slurm automatically sets $SLURM_ARRAY_TASK_ID variable
# Can use $SLURM_ARRAY_TASK_ID to specify the file names and other variables.
## -----------------------------------------------------------------------------

## ----------------------- COMPUTATIONAL CONFIGS -------------------------------
#SBATCH --nodes=1               ## number of nodes the job will use
#SBATCH --ntasks=1              ## number of processes to launch for each array iteration (set to 1 since we spawn our own subprocesses)
#SBATCH --cpus-per-task=8       ## number of cores the job needs
#SBATCH --mem-per-cpu=8G        ## memory per CPU
#SBATCH --time=72:00:00         ## time limit for each array task
#SBATCH --comment="preemption=yes;requeue=true"
## -----------------------------------------------------------------------------


## ----------------------- OUTPUT AND ERROR CONFIGS ----------------------------

#SBATCH --output=hpc/outputs/%x_%j.out ## Output file (%x is the job name, %j is the job ID)
#SBATCH --error=hpc/outputs/%x_%j.err ## Error file (%x is the job name, %j is the job ID)

#SBATCH --mail-type=begin,fail,end    ## send email when the job starts, fails, or ends
#SBATCH --mail-user=n.imel@nyu.edu  ## use this email address
## -----------------------------------------------------------------------------


# Run command hostname and assign output to a variable
hn=`hostname`
echo "Running job on host $hn"

echo "I am job SLURM_JOB_ID = $SLURM_JOB_ID"


# Run actual job

# Define the Hydra overrides as variables

# Actual programs
INPUT=hpc/configs/canonical_curve.txt
HYDRA_OVERRIDES=$(head -n 1 "$INPUT")


singularity exec --overlay /scratch/ni2128/singularity-envs/overlay-ibsg.ext3:ro \
    /share/apps/images/cuda12.3.2-cudnn9.0.0-ubuntu-22.04.4.sif \
    /bin/bash -c "source /ext3/env.sh; export HYDRA_FULL_ERROR=1; time ./hpc/scripts/curve.sh $HYDRA_OVERRIDES"

