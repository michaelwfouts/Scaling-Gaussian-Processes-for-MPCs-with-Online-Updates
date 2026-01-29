# Scaling Gaussian Processes for MPCs with Online Updates: A Framework for Model Selection and Re-identification in Big Data Process Controls

This repository contains the code and data associated with the paper **"Scaling Gaussian Processes for MPCs with Online Updates: A Framework for Model Selection and Re-identification in Big Data Process Controls"**. 

## Overview

This project presents a comprehensive framework for selecting appropriate Gaussian Process (GP) models and establishing re-identification metrics for training online Model Predictive Controllers (MPCs). The framework is validated using a cascaded tanks experiment, addressing challenges in big data process controls.

## Repository Structure

The repository is organized into five main stages, reflecting the workflow from offline analysis to experimental implementation:

### [1. Offline Analysis](1_Offline_Analysis/)
This directory contains notebooks and data for the initial offline analysis and comparison of different GP kernels and decomposition techniques.
*   **Notebooks:** Comparison of base cases (Bernoulli, Exponential, Matern, RBF) and decomposition methods (BSS-ANOVA, Exponential, Local GP).
*   **Data:** Contains datasets used for offline model evaluation.

### [2. MPC Development and Validation](2_MPC_Development_and_Validation/)
Focuses on the simulation and initial development of the MPC system for the cascaded tanks.
*   **Simulations:** `a_Cascaded_Tanks_Simulation.ipynb` for system modeling.
*   **PID Control:** `b_PID_Data_Collection.py` for gathering baseline control data.
*   **MPC Implementation:** Scripts for initial training (`c_Initial_MPC_Training.ipynb`) and implementation (`d_MPC_Implementation.py`).

### [3. Model Retraining Trigger](3_Model_Retraining_Trigger/)
Investigates various metrics to determine the optimal time for model re-identification/retraining.
*   **Metrics Evaluated:** 
    *   GP Uncertainty (`a_GP_Uncertainty.py`)
    *   Integral of Time-weighted Absolute Error (`b_ITAE.py`)
    *   Covariance Shift (`c_Covariance_Shift.py`)
    *   Model Predictive ITAE (`d_MP_ITAE.py`)
*   **Study Script:** `Retrain_Trigger_Study.sh` allows for batch execution of the retraining study using SLURM for HPC systems.

### [4. Online Updates](4_Online_Updates/)
Implements and compares different strategies for updating the GP models online.
*   **Methods:**
    *   **FoKL:** `b_FoKL.py`, `b_FoKL_with_prior.py`
    *   **Local GPs:** `c_Local_GP.py`
    *   **Sparse GPs:** `d_kmeans.py`, `e_MML.py`
*   **Helper Functions:** Specialized helper scripts for each method (e.g., `helper_functions_FoKL.py`).

### [5. Experimental Setup](5_Experimental_Setup/)
Contains the code used for the physical cascaded tanks experiment validation.
*   **Python Arduino Scripts:** `a_Verification_Test_Code.py` and `b_PID_Test.py`.
*   **Online Training:** Scripts for running the experiment with difference models and retraining strategies (e.g., `d_FoKL_with_retrain.py`, `f_sqrt_with_retrain.py`).
*   **Hardware Interface:** `Arduino_Python_Interface/` (implied by folder structure context).

## Installation

To install the necessary dependencies, run:

```bash
pip install -r requirements.txt
```

## Usage

Each directory allows for independent execution of its specific stage in the pipeline. Refer to the specific folder's scripts to reproduce the analysis or experiments described in the paper.