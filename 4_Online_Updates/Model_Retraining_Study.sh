#!/bin/bash

#SBATCH --partition=gpu_2day
#SBATCH --job-name=Model_Retraining
#SBATCH --time=0-02:00:00
#SBATCH -c 8

module load conda
conda activate online_mpc
# python 4_Online_Updates/b_FoKL_with_prior.py
# python 4_Online_Updates/b_FoKL.py
# python 4_Online_Updates/c_Local_GP.py
# python 4_Online_Updates/c_Local_GP_norm.py
# python 4_Online_Updates/d_kmeans.py
# python 4_Online_Updates/d_kmeans_norm.py
# python 4_Online_Updates/e_MML.py
python 4_Online_Updates/e_MML_norm.py