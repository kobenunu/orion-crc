#!/bin/bash

################################################################################################
### sbatch configuration parameters must start with #SBATCH and must precede any other commands.
### To ignore, just add another # - like so: ##SBATCH
################################################################################################

#SBATCH --partition main			### specify partition name where to run a job. change only if you have a matching qos!! main: all nodes; gtx1080: 1080 gpu card nodes; rtx2080: 2080 nodes; teslap100: p100 nodes; titanrtx: titan nodes
#SBATCH --time 7-00:00:00			### limit the time of job running. Make sure it is not greater than the partition time limit!! Format: D-H:MM:SS
#SBATCH --job-name st_classification_tissue_wise			### name of the job
#SBATCH --output logs/probing/%A_%a.out			       ### output log for running job - %A for array job ID, %a for array index
#SBATCH --gpus=0				### number of GPUs, allocating more than 1 requires IT team's permission. Example to request 3090 gpu: #SBATCH --gpus=rtx_3090:1

# Note: the following 4 lines are commented out
#SBATCH --mail-user=nunu@post.bgu.ac.il	### user's email for sending job status messages
#SBATCH --mail-type=ALL			### conditions for sending the email. ALL,BEGIN,END,FAIL, REQUEU, NONE
#SBATCH --mem=59G				### ammount of RAM memory, allocating more than 60G requires IT team's permission
#SBATCH --array=0          ### define job array with indices
#SBATCH --cpus-per-task=1
################  Following lines will be executed by a compute node    #######################

### Print some data to output file ###
echo `date`
echo -e "\nSLURM_JOBID:\t\t" $SLURM_JOBID
echo -e "SLURM_JOB_NODELIST:\t" $SLURM_JOB_NODELIST "\n\n"

### Array of python commands
commands=(
    "python -u -m predict_protein_intensities"
)

### Start your code below ####
module load anaconda				### load anaconda module (must be present when working with conda environments)
source activate tnbc_multimodal_env				### activate a conda environment, replace my_env with your conda environment
cd /mnt/new_groups/assafza_group/assafza/kobe/orion-crc			### change the working directory to the project folder
### Run the command corresponding to the array index
eval ${commands[$SLURM_ARRAY_TASK_ID]}
