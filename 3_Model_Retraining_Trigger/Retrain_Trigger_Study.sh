#!/bin/bash

#SBATCH --partition=gpu_2day
#SBATCH --job-name=Exponential_Kernel
#SBATCH --time=0-02:00:00
#SBATCH -c 8

module load conda
conda activate online_mpc
# python 3_Model_Retraining_Trigger_window/a_GP_Uncertainty.py
python 3_Model_Retraining_Trigger_window/b_ITAE.py
# python 3_Model_Retraining_Trigger_window/c_Covariance_Shift.py
# python 3_Model_Retraining_Trigger_window/d_MP_ITAE.py