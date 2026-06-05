"""
Multi-Setpoint Stability Analysis for GP-MPC Cascaded Tanks System

This script analyzes local DISCRETE-TIME stability across the full operating range 
(5-25 inches) by computing eigenvalues at equilibrium points for multiple setpoints.

For discrete-time systems with sampling time Δt = 3s, stability requires all 
eigenvalues to lie inside the unit circle (magnitude < 1).
"""

import numpy as np
import os
import sys
from scipy.linalg import eig, solve_discrete_are
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

# Add parent directory to path to import FoKL
sys.path.append('..')
from src import FoKLRoutines

# Identify the parent directory of the current file
dir_path = Path(__file__).resolve().parent

# Set the working directory
os.chdir(dir_path)

# --- System Parameters (from TankSimulator defaults) ---
a1 = 0.10      # Cross-sectional area of outlet hole 1 (in^2)
a2 = 0.04      # Cross-sectional area of outlet hole 2 (in^2)
A1 = 11.79     # Cross-sectional area of Tank 1 (in^2)
A2 = 11.79     # Cross-sectional area of Tank 2 (in^2)
g = 386.1      # Acceleration due to gravity (in/s^2)
max_inflow = 6.77  # Maximum inflow rate (in^3/s) when valve is fully open

# --- MPC Parameters (from b_FoKL.py) ---
TIME_STEP = 3  # Sampling time in seconds
Q2 = 1         # Penalty on Tank 2 height error
R = 1e-5       # Penalty on control effort

# --- Analysis Configuration ---
SETPOINT_MIN = 5   # Minimum setpoint (inches)
SETPOINT_MAX = 25  # Maximum setpoint (inches)
SETPOINT_STEP = 1  # Increment (inches)


def compute_equilibrium(setpoint):
    """Compute the equilibrium state (h1*, h2*, u*) for a given setpoint."""
    h2_eq = setpoint
    h1_eq = (a2 / a1)**2 * h2_eq
    q_out_1 = a1 * np.sqrt(2 * g * h1_eq)
    u_eq = (q_out_1 / max_inflow) * 100
    return h1_eq, h2_eq, u_eq


def compute_plant_jacobian(h1_eq, h2_eq, u_eq):
    """Compute the Jacobian matrices A and B for the linearized plant model."""
    dq_out_1_dh1 = a1 * g / np.sqrt(2 * g * h1_eq) if h1_eq > 0 else 0
    dq_out_2_dh2 = a2 * g / np.sqrt(2 * g * h2_eq) if h2_eq > 0 else 0
    
    A11 = -dq_out_1_dh1 / A1
    A12 = 0
    A21 = dq_out_1_dh1 / A2
    A22 = -dq_out_2_dh2 / A2
    
    A_plant = np.array([[A11, A12],
                        [A21, A22]])
    
    B1 = max_inflow / 100 / A1
    B2 = 0
    
    B_plant = np.array([[B1],
                        [B2]])
    
    return A_plant, B_plant


def compute_gp_jacobian(gp_model_h1, gp_model_h2, h1_eq, h2_eq, u_eq):
    """Compute the Jacobian of the GP model predictions using finite differences."""
    epsilon = 1e-5
    
    x_eq = np.array([[u_eq, h1_eq, h2_eq]])
    dh1_dt_nom = float(gp_model_h1.evaluate(inputs=x_eq, clean=True, SingleInstance=True))
    dh2_dt_nom = float(gp_model_h2.evaluate(inputs=x_eq, clean=True, SingleInstance=True))
    
    # Perturb h1
    x_h1_plus = np.array([[u_eq, h1_eq + epsilon, h2_eq]])
    dh1_dt_h1_plus = float(gp_model_h1.evaluate(inputs=x_h1_plus, clean=True, SingleInstance=True))
    dh2_dt_h1_plus = float(gp_model_h2.evaluate(inputs=x_h1_plus, clean=True, SingleInstance=True))
    
    A11_gp = (dh1_dt_h1_plus - dh1_dt_nom) / epsilon
    A21_gp = (dh2_dt_h1_plus - dh2_dt_nom) / epsilon
    
    # Perturb h2
    x_h2_plus = np.array([[u_eq, h1_eq, h2_eq + epsilon]])
    dh1_dt_h2_plus = float(gp_model_h1.evaluate(inputs=x_h2_plus, clean=True, SingleInstance=True))
    dh2_dt_h2_plus = float(gp_model_h2.evaluate(inputs=x_h2_plus, clean=True, SingleInstance=True))
    
    A12_gp = (dh1_dt_h2_plus - dh1_dt_nom) / epsilon
    A22_gp = (dh2_dt_h2_plus - dh2_dt_nom) / epsilon
    
    A_gp = np.array([[A11_gp, A12_gp],
                     [A21_gp, A22_gp]])
    
    # Perturb u
    x_u_plus = np.array([[u_eq + epsilon, h1_eq, h2_eq]])
    dh1_dt_u_plus = float(gp_model_h1.evaluate(inputs=x_u_plus, clean=True, SingleInstance=True))
    dh2_dt_u_plus = float(gp_model_h2.evaluate(inputs=x_u_plus, clean=True, SingleInstance=True))
    
    B1_gp = (dh1_dt_u_plus - dh1_dt_nom) / epsilon
    B2_gp = (dh2_dt_u_plus - dh2_dt_nom) / epsilon
    
    B_gp = np.array([[B1_gp],
                     [B2_gp]])
    
    return A_gp, B_gp


def compute_lqr_gain(A, B, Q, R):
    """Compute the LQR feedback gain K that approximates the MPC controller."""
    Ad = np.eye(2) + A * TIME_STEP
    Bd = B * TIME_STEP
    
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.inv(R + Bd.T @ P @ Bd) @ (Bd.T @ P @ Ad)
    
    return K


def analyze_eigenvalues(A, B, K, dt):
    """Compute eigenvalues for open-loop and closed-loop discrete-time systems.
    
    For discrete-time systems, stability requires eigenvalues inside the unit circle.
    """
    # Discretize using Euler method
    Ad = np.eye(2) + A * dt
    Bd = B * dt
    
    eigenvalues_open, _ = eig(Ad)
    
    A_cl_discrete = Ad - Bd @ K
    eigenvalues_closed, _ = eig(A_cl_discrete)
    
    # Discrete-time stability criterion: magnitude < 1
    open_loop_stable = np.all(np.abs(eigenvalues_open) < 1)
    closed_loop_stable = np.all(np.abs(eigenvalues_closed) < 1)
    
    # Stability margins (distance from unit circle)
    margin_open = 1 - np.max(np.abs(eigenvalues_open)) if open_loop_stable else np.nan
    margin_closed = 1 - np.max(np.abs(eigenvalues_closed)) if closed_loop_stable else np.nan
    
    return eigenvalues_open, eigenvalues_closed, open_loop_stable, closed_loop_stable, margin_open, margin_closed


def main():
    """Main analysis routine."""
    print("\n" + "="*70)
    print("MULTI-SETPOINT STABILITY ANALYSIS")
    print("GP-MPC Cascaded Tanks System")
    print("="*70)
    print(f"\nAnalyzing stability from {SETPOINT_MIN} to {SETPOINT_MAX} inches")
    print(f"Step size: {SETPOINT_STEP} inch(es)")
    
    # Load GP models (both initial and final)
    print("\nLoading FoKL models...")
    try:
        gp_model_h1_initial = FoKLRoutines.load('GP_Models/h1_model.fokl', directory=None)
        gp_model_h2_initial = FoKLRoutines.load('GP_Models/h2_model.fokl', directory=None)
        print("Successfully loaded initial FoKL models")
        
        gp_model_h1_final = FoKLRoutines.load('GP_Models/h1_model_final.fokl', directory=None)
        gp_model_h2_final = FoKLRoutines.load('GP_Models/h2_model_final.fokl', directory=None)
        print("Successfully loaded final FoKL models")
    except Exception as e:
        print(f"Error loading models: {e}")
        return
    
    # Initialize storage for results
    setpoints = np.arange(SETPOINT_MIN, SETPOINT_MAX + SETPOINT_STEP, SETPOINT_STEP)
    results = []
    
    # LQR cost matrices
    Q = np.array([[0, 0],
                  [0, Q2]])
    R_mat = np.array([[R]])
    
    print("\n" + "="*70)
    print("COMPUTING STABILITY FOR EACH SETPOINT...")
    print("="*70)
    
    # Analyze each setpoint
    for setpoint in setpoints:
        print(f"\nAnalyzing setpoint: {setpoint:.1f} inches...", end=" ")
        
        # Compute equilibrium
        h1_eq, h2_eq, u_eq = compute_equilibrium(setpoint)
        
        # Compute Jacobians for all three models
        A_plant, B_plant = compute_plant_jacobian(h1_eq, h2_eq, u_eq)
        A_gp_initial, B_gp_initial = compute_gp_jacobian(gp_model_h1_initial, gp_model_h2_initial, h1_eq, h2_eq, u_eq)
        A_gp_final, B_gp_final = compute_gp_jacobian(gp_model_h1_final, gp_model_h2_final, h1_eq, h2_eq, u_eq)
        
        # Compute LQR gains for all three models
        K_plant = compute_lqr_gain(A_plant, B_plant, Q, R_mat)
        K_gp_initial = compute_lqr_gain(A_gp_initial, B_gp_initial, Q, R_mat)
        K_gp_final = compute_lqr_gain(A_gp_final, B_gp_final, Q, R_mat)
        
        # Analyze eigenvalues for plant model
        eigs_open_plant, eigs_closed_plant, stable_open_plant, stable_closed_plant, margin_open_plant, margin_closed_plant = \
            analyze_eigenvalues(A_plant, B_plant, K_plant, TIME_STEP)
        
        # Analyze eigenvalues for initial GP model
        eigs_open_gp_initial, eigs_closed_gp_initial, stable_open_gp_initial, stable_closed_gp_initial, margin_open_gp_initial, margin_closed_gp_initial = \
            analyze_eigenvalues(A_gp_initial, B_gp_initial, K_gp_initial, TIME_STEP)
        
        # Analyze eigenvalues for final GP model
        eigs_open_gp_final, eigs_closed_gp_final, stable_open_gp_final, stable_closed_gp_final, margin_open_gp_final, margin_closed_gp_final = \
            analyze_eigenvalues(A_gp_final, B_gp_final, K_gp_final, TIME_STEP)
        
        # Store results (convert to scalars to avoid deprecation warning)
        results.append({
            'setpoint': setpoint,
            'h1_eq': h1_eq,
            'h2_eq': h2_eq,
            'u_eq': u_eq,
            # Plant model - open loop
            'plant_open_eig1_real': float(np.real(eigs_open_plant[0])),
            'plant_open_eig1_imag': float(np.imag(eigs_open_plant[0])),
            'plant_open_eig2_real': float(np.real(eigs_open_plant[1])),
            'plant_open_eig2_imag': float(np.imag(eigs_open_plant[1])),
            'plant_open_stable': stable_open_plant,
            'plant_open_margin': margin_open_plant,
            # Plant model - closed loop
            'plant_closed_eig1_real': float(np.real(eigs_closed_plant[0])),
            'plant_closed_eig1_imag': float(np.imag(eigs_closed_plant[0])),
            'plant_closed_eig2_real': float(np.real(eigs_closed_plant[1])),
            'plant_closed_eig2_imag': float(np.imag(eigs_closed_plant[1])),
            'plant_closed_stable': stable_closed_plant,
            'plant_closed_margin': margin_closed_plant,
            # Initial GP model - open loop
            'gp_initial_open_eig1_real': float(np.real(eigs_open_gp_initial[0])),
            'gp_initial_open_eig1_imag': float(np.imag(eigs_open_gp_initial[0])),
            'gp_initial_open_eig2_real': float(np.real(eigs_open_gp_initial[1])),
            'gp_initial_open_eig2_imag': float(np.imag(eigs_open_gp_initial[1])),
            'gp_initial_open_stable': stable_open_gp_initial,
            'gp_initial_open_margin': margin_open_gp_initial,
            # Initial GP model - closed loop
            'gp_initial_closed_eig1_real': float(np.real(eigs_closed_gp_initial[0])),
            'gp_initial_closed_eig1_imag': float(np.imag(eigs_closed_gp_initial[0])),
            'gp_initial_closed_eig2_real': float(np.real(eigs_closed_gp_initial[1])),
            'gp_initial_closed_eig2_imag': float(np.imag(eigs_closed_gp_initial[1])),
            'gp_initial_closed_stable': stable_closed_gp_initial,
            'gp_initial_closed_margin': margin_closed_gp_initial,
            # Final GP model - open loop
            'gp_final_open_eig1_real': float(np.real(eigs_open_gp_final[0])),
            'gp_final_open_eig1_imag': float(np.imag(eigs_open_gp_final[0])),
            'gp_final_open_eig2_real': float(np.real(eigs_open_gp_final[1])),
            'gp_final_open_eig2_imag': float(np.imag(eigs_open_gp_final[1])),
            'gp_final_open_stable': stable_open_gp_final,
            'gp_final_open_margin': margin_open_gp_final,
            # Final GP model - closed loop
            'gp_final_closed_eig1_real': float(np.real(eigs_closed_gp_final[0])),
            'gp_final_closed_eig1_imag': float(np.imag(eigs_closed_gp_final[0])),
            'gp_final_closed_eig2_real': float(np.real(eigs_closed_gp_final[1])),
            'gp_final_closed_eig2_imag': float(np.imag(eigs_closed_gp_final[1])),
            'gp_final_closed_stable': stable_closed_gp_final,
            'gp_final_closed_margin': margin_closed_gp_final,
        })
        
        status_initial = "Success" if stable_closed_gp_initial else "Failure"
        status_final = "Success" if stable_closed_gp_final else "Failure"
        print(f"Initial: {status_initial} | Final: {status_final}")
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Save results
    # df.to_csv('stability_results.csv', index=False)
    # print(f"\nResults saved to: stability_results.csv")
    
    # Print summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    all_stable_plant = df['plant_closed_stable'].all()
    all_stable_gp_initial = df['gp_initial_closed_stable'].all()
    all_stable_gp_final = df['gp_final_closed_stable'].all()
    
    print(f"\nTotal setpoints analyzed: {len(df)}")
    print(f"Range: {SETPOINT_MIN} to {SETPOINT_MAX} inches")
    
    print(f"\n--- Plant Model (Physical System) ---")
    print(f"Closed-loop stable at ALL setpoints: {'YES' if all_stable_plant else 'NO'}")
    if all_stable_plant:
        print(f"Minimum stability margin: {df['plant_closed_margin'].min():.6f}")
        print(f"Maximum stability margin: {df['plant_closed_margin'].max():.6f}")
        print(f"Mean stability margin:    {df['plant_closed_margin'].mean():.6f}")
    
    print(f"\n--- Initial FoKL Model ---")
    print(f"Closed-loop stable at ALL setpoints: {'YES' if all_stable_gp_initial else 'NO'}")
    if all_stable_gp_initial:
        print(f"Minimum stability margin: {df['gp_initial_closed_margin'].min():.6f}")
        print(f"Maximum stability margin: {df['gp_initial_closed_margin'].max():.6f}")
        print(f"Mean stability margin:    {df['gp_initial_closed_margin'].mean():.6f}")
    
    print(f"\n--- Final FoKL Model (After Retraining) ---")
    print(f"Closed-loop stable at ALL setpoints: {'YES' if all_stable_gp_final else 'NO'}")
    if all_stable_gp_final:
        print(f"Minimum stability margin: {df['gp_final_closed_margin'].min():.6f}")
        print(f"Maximum stability margin: {df['gp_final_closed_margin'].max():.6f}")
        print(f"Mean stability margin:    {df['gp_final_closed_margin'].mean():.6f}")
    
    # Generate visualizations
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS...")
    print("="*70)
    
    create_stability_plots(df)
    
    # Final conclusion
    print("\n" + "="*70)
    print("CONCLUSION")
    print("="*70)
    if all_stable_plant and all_stable_gp_initial and all_stable_gp_final:
        print("ALL THREE MODELS are LOCALLY ASYMPTOTICALLY STABLE across")
        print(f"   the ENTIRE operating range ({SETPOINT_MIN}-{SETPOINT_MAX} inches).")
        print("\n   All eigenvalues lie INSIDE the unit circle at every equilibrium")
        print("   point, confirming discrete-time stability (with Δt = 3s) for small")
        print("   deviations from any setpoint in this range.")
        print("\n   Both initial and retrained FoKL models maintain stability.")
    else:
        print("Instability detected at one or more setpoints.")
        if not all_stable_plant:
            print("    - Plant model: UNSTABLE")
        if not all_stable_gp_initial:
            print("    - Initial FoKL model: UNSTABLE")
        if not all_stable_gp_final:
            print("    - Final FoKL model: UNSTABLE")
        print("    Further investigation required.")
    print("="*70)


def create_stability_plots(df):
    """Generate visualization of stability margins across operating range."""
    
    # Create single figure for stability margins
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    fig.patch.set_facecolor('white')
    
    # Plot stability margins for all three models
    ax.plot(df['setpoint'], df['plant_closed_margin'], 
            '-', linewidth=2.5, marker='o', markersize=6, label='Plant Model')
    ax.plot(df['setpoint'], df['gp_initial_closed_margin'], 
            '-', linewidth=2.5, marker='^', markersize=6, label='Initial Decomposed GP Model')
    ax.plot(df['setpoint'], df['gp_final_closed_margin'], 
            '-', linewidth=2.5, marker='s', markersize=6, label='Final Decomposed GP Model')
    
    ax.set_xlabel('Setpoint (in)', fontsize=12)
    ax.tick_params(labelsize=12)
    ax.set_ylabel('Stability Margin (distance to unit circle)', fontsize=12)
    # ax.set_title('Discrete-Time Closed Loop Stability Margins Across Operating Range', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3)

    # Save and display
    plt.tight_layout()
    plt.savefig('a_stability_margins.png', dpi=300, bbox_inches='tight')
    print("Saved: a_stability_margins.png")
    
    print("\nVisualization generated successfully!")

if __name__ == "__main__":
    main()
