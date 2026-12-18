#!/bin/bash

#SBATCH --account=torch_pr_734_general


## ---------------------------- ARRAY CONFIGS ----------------------------------
#SBATCH --job-name=arr_sim   ## name of the job.
#SBATCH --array=408-816         ## number of array tasks
## Slurm automatically sets $SLURM_ARRAY_TASK_ID variable 
## Can use $SLURM_ARRAY_TASK_ID to specify the file names and other variables.
## -----------------------------------------------------------------------------

## ----------------------- COMPUTATIONAL CONFIGS -------------------------------
#SBATCH --nodes=1               ## number of nodes the job will use
#SBATCH --ntasks=1              ## number of processes to launch for each array iteration (set to 1 since we spawn our own subprocesses)
#SBATCH --cpus-per-task=1       ## number of cores the job needs
#SBATCH --mem-per-cpu=8G        ## memory per CPU
#SBATCH --time=72:00:00         ## time limit for each array task
##SBATCH --comment="preemption=yes;requeue=true"
## -----------------------------------------------------------------------------


## ----------------------- OUTPUT AND ERROR CONFIGS ----------------------------

#SBATCH --output=hpc/outputs/%A_%a.out ## Output file, %A = JobID, %a = ArrayTaskID
#SBATCH --error=hpc/outputs/%A_%a.err ## Error file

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
INPUT=hpc/configs/sim.txt
HYDRA_OVERRIDES=$(awk "NR==$SLURM_ARRAY_TASK_ID" $INPUT)


# Run the Singularity container with the Hydra overrides
# we may need to create a new singularity container, but this repo contains minimal dependencies.

singularity exec --overlay /scratch/ni2128/singularity-envs/overlay-ibsg.ext3:ro \
    /share/apps/images/cuda12.3.2-cudnn9.0.0-ubuntu-22.04.4.sif \
    /bin/bash -c "source /ext3/env.sh; export HYDRA_FULL_ERROR=1; time ./hpc/scripts/measure.sh $HYDRA_OVERRIDES"
