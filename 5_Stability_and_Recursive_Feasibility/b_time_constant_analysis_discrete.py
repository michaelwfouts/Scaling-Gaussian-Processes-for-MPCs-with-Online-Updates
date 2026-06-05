"""
Time Constant Analysis for Cascaded Tanks Physical System (DISCRETE-TIME)

This script computes the time constants of the linearized discrete-time plant model
across the full operating range (5-25 inches) by analyzing eigenvalues at 
equilibrium points.

For discrete-time systems with sampling period Δt = 3s, eigenvalues must satisfy
|λ| < 1 for stability. Time constants are computed by converting discrete eigenvalues
to their continuous-time equivalents.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import eig, solve_discrete_are
import os
from pathlib import Path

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

# --- MPC Parameters (for closed-loop analysis) ---
TIME_STEP = 3  # Sampling time in seconds
Q2 = 1         # Penalty on Tank 2 height error
R = 1e-5       # Penalty on control effort

# --- Analysis Configuration ---
SETPOINT_MIN = 5   # Minimum setpoint (inches)
SETPOINT_MAX = 25  # Maximum setpoint (inches)
SETPOINT_STEP = 1  # Increment (inches)


def compute_equilibrium(setpoint):
    """
    Compute the equilibrium state (h1*, h2*, u*) for a given setpoint.
    
    At equilibrium, inflow equals outflow for both tanks.
    
    Args:
        setpoint: Desired Tank 2 height (inches)
        
    Returns:
        h1_eq: Equilibrium Tank 1 height (inches)
        h2_eq: Equilibrium Tank 2 height (inches)
        u_eq: Equilibrium valve percentage (%)
    """
    h2_eq = setpoint
    
    # From steady-state flow balance: q_out_2 = q_out_1
    # a2*sqrt(2*g*h2) = a1*sqrt(2*g*h1)
    # Therefore: h1 = (a2/a1)^2 * h2
    h1_eq = (a2 / a1)**2 * h2_eq
    
    # Required inflow to maintain equilibrium
    q_out_1 = a1 * np.sqrt(2 * g * h1_eq)
    u_eq = (q_out_1 / max_inflow) * 100
    
    return h1_eq, h2_eq, u_eq


def compute_plant_jacobian(h1_eq, h2_eq, u_eq):
    """
    Compute the Jacobian matrices A and B for the linearized plant model.
    
    Linearization of nonlinear dynamics:
        dh1/dt = (u*max_inflow/100)/A1 - a1*sqrt(2*g*h1)/A1
        dh2/dt = a1*sqrt(2*g*h1)/A2 - a2*sqrt(2*g*h2)/A2
    
    Args:
        h1_eq: Equilibrium Tank 1 height (inches)
        h2_eq: Equilibrium Tank 2 height (inches)
        u_eq: Equilibrium valve percentage (%)
        
    Returns:
        A_plant: State matrix (2x2)
        B_plant: Input matrix (2x1)
    """
    # Partial derivatives of outflow rates w.r.t. heights
    # d/dh[a*sqrt(2*g*h)] = a*g/sqrt(2*g*h)
    dq_out_1_dh1 = a1 * g / np.sqrt(2 * g * h1_eq) if h1_eq > 0 else 0
    dq_out_2_dh2 = a2 * g / np.sqrt(2 * g * h2_eq) if h2_eq > 0 else 0
    
    # State matrix A (continuous time)
    # dh1/dt depends negatively on h1 (outflow increases with height)
    A11 = -dq_out_1_dh1 / A1
    A12 = 0  # Tank 2 doesn't affect Tank 1 directly
    
    # dh2/dt depends positively on h1 (more inflow from Tank 1)
    # and negatively on h2 (more outflow with height)
    A21 = dq_out_1_dh1 / A2
    A22 = -dq_out_2_dh2 / A2
    
    A_plant = np.array([[A11, A12],
                        [A21, A22]])
    
    # Input matrix B (continuous time)
    # Only Tank 1 is directly affected by valve
    B1 = max_inflow / 100 / A1
    B2 = 0
    
    B_plant = np.array([[B1],
                        [B2]])
    
    return A_plant, B_plant


def compute_time_constants(eigenvalues_discrete, dt):
    """
    Compute time constants from eigenvalues of DISCRETE-TIME linearized system.
    
    For a discrete-time system with sampling period dt and eigenvalue λd,
    the equivalent continuous-time eigenvalue is:
        λc = ln(λd) / dt
    
    For stable discrete systems (|λd| < 1), the time constant τ is:
        τ = -dt / ln(|λd|)
    
    This represents the time for the mode to decay to 1/e (≈37%) of its initial value.
    
    The dominant (slowest) time constant determines settling time:
        t_settle(95%) ≈ 3 * τ_dominant
        t_settle(98%) ≈ 4 * τ_dominant
    
    Args:
        eigenvalues_discrete: Array of discrete-time eigenvalues
        dt: Sampling period (seconds)
        
    Returns:
        time_constants: Array of time constants (seconds)
        dominant_tc: Largest (slowest) time constant (seconds)
        settling_time_95: 95% settling time (seconds)
        settling_time_98: 98% settling time (seconds)
    """
    time_constants = []
    
    for eig_val in eigenvalues_discrete:
        magnitude = np.abs(eig_val)
        if magnitude < 1:  # Stable discrete eigenvalue
            if magnitude > 1e-10:  # Avoid log(0)
                tc = -dt / np.log(magnitude)
                time_constants.append(tc)
            else:
                time_constants.append(np.inf)
        else:  # Unstable eigenvalue
            time_constants.append(np.inf)
    
    time_constants = np.array(time_constants)
    
    # Sort ascending: index 0 = fast mode, index 1 = slow mode
    sort_idx = np.argsort(time_constants)
    time_constants = time_constants[sort_idx]
    
    # Dominant time constant (slowest mode)
    finite_tcs = time_constants[time_constants != np.inf]
    if len(finite_tcs) > 0:
        dominant_tc = np.max(finite_tcs)
        settling_time_95 = 3 * dominant_tc
        settling_time_98 = 4 * dominant_tc
    else:
        dominant_tc = np.inf
        settling_time_95 = np.inf
        settling_time_98 = np.inf
    
    return time_constants, dominant_tc, settling_time_95, settling_time_98


def compute_approximate_time_constants(h1_eq, h2_eq):
    """
    Compute approximate single-tank time constants from physical parameters.
    
    For a single tank with outlet: τ ≈ A / (dq/dh)
    This gives a rough estimate of individual tank response times.
    
    Args:
        h1_eq: Equilibrium Tank 1 height (inches)
        h2_eq: Equilibrium Tank 2 height (inches)
        
    Returns:
        tau1_approx: Approximate Tank 1 time constant (seconds)
        tau2_approx: Approximate Tank 2 time constant (seconds)
    """
    # Tank 1 time constant (simplified single-tank model)
    dq_out_1_dh1 = a1 * g / np.sqrt(2 * g * h1_eq) if h1_eq > 0 else 1e-8
    tau1_approx = A1 / dq_out_1_dh1
    
    # Tank 2 time constant (simplified single-tank model)
    dq_out_2_dh2 = a2 * g / np.sqrt(2 * g * h2_eq) if h2_eq > 0 else 1e-8
    tau2_approx = A2 / dq_out_2_dh2
    
    return tau1_approx, tau2_approx


def compute_lqr_gain(A, B, Q, R):
    """
    Compute the LQR feedback gain K that approximates the MPC controller.
    
    This uses the Discrete-Time Algebraic Riccati Equation (DARE) to find
    the optimal feedback gain for the linearized system.
    
    Args:
        A: Continuous-time state matrix (2x2)
        B: Continuous-time input matrix (2x1)
        Q: State weighting matrix (2x2)
        R: Input weighting matrix (1x1)
        
    Returns:
        K: LQR feedback gain matrix (1x2)
        Ad: Discretized state matrix
        Bd: Discretized input matrix
    """
    # Discretize using forward Euler
    Ad = np.eye(2) + A * TIME_STEP
    Bd = B * TIME_STEP
    
    # Solve DARE
    P = solve_discrete_are(Ad, Bd, Q, R)
    
    # Compute LQR gain
    K = np.linalg.inv(R + Bd.T @ P @ Bd) @ (Bd.T @ P @ Ad)
    
    return K, Ad, Bd


def main():
    """Main analysis routine."""
    print("\n" + "="*70)
    print("TIME CONSTANT ANALYSIS")
    print("Cascaded Tanks Physical System")
    print("="*70)
    print(f"\nAnalyzing setpoints from {SETPOINT_MIN} to {SETPOINT_MAX} inches")
    print(f"Step size: {SETPOINT_STEP} inch(es)")
    
    # Initialize storage for results
    setpoints = np.arange(SETPOINT_MIN, SETPOINT_MAX + SETPOINT_STEP, SETPOINT_STEP)
    results = []
    
    # LQR cost matrices for closed-loop analysis
    Q = np.array([[0, 0],
                  [0, Q2]])
    R_mat = np.array([[R]])
    
    print("\n" + "="*70)
    print("COMPUTING TIME CONSTANTS FOR EACH SETPOINT...")
    print("="*70)
    
    # Analyze each setpoint
    for setpoint in setpoints:
        print(f"\n--- Setpoint: {setpoint:.1f} inches ---")
        
        # Step 1: Compute equilibrium
        h1_eq, h2_eq, u_eq = compute_equilibrium(setpoint)
        print(f"  Equilibrium: h1*={h1_eq:.3f} in, h2*={h2_eq:.3f} in, u*={u_eq:.3f}%")
        
        # Step 2: Compute Jacobian
        A_plant, B_plant = compute_plant_jacobian(h1_eq, h2_eq, u_eq)
        
        # Step 3: Compute LQR gain for closed-loop
        K, Ad, Bd = compute_lqr_gain(A_plant, B_plant, Q, R_mat)
        
        # Step 4: Compute eigenvalues (OPEN-LOOP) - DISCRETE
        # Sort by magnitude ascending: index 0 = fast mode, index 1 = slow mode
        eigenvalues_open_discrete, _ = eig(Ad)
        open_sort_idx = np.argsort(np.abs(eigenvalues_open_discrete))
        eigenvalues_open_discrete = eigenvalues_open_discrete[open_sort_idx]
        
        # Step 5: Compute eigenvalues (CLOSED-LOOP) - DISCRETE
        A_closed_discrete = Ad - Bd @ K
        eigenvalues_closed_discrete, _ = eig(A_closed_discrete)
        closed_sort_idx = np.argsort(np.abs(eigenvalues_closed_discrete))
        eigenvalues_closed_discrete = eigenvalues_closed_discrete[closed_sort_idx]
        
        # Step 6: Compute time constants from eigenvalues (OPEN-LOOP)
        time_constants_open, dominant_tc_open, settle_95_open, settle_98_open = compute_time_constants(eigenvalues_open_discrete, TIME_STEP)
        
        # Step 7: Compute time constants from eigenvalues (CLOSED-LOOP)
        time_constants_closed, dominant_tc_closed, settle_95_closed, settle_98_closed = compute_time_constants(eigenvalues_closed_discrete, TIME_STEP)
        
        # Step 8: Compute approximate single-tank time constants
        tau1_approx, tau2_approx = compute_approximate_time_constants(h1_eq, h2_eq)
        
        # Step 9: Check stability (DISCRETE: |λ| < 1)
        is_stable_open = all(np.abs(eigenvalues_open_discrete) < 1)
        is_stable_closed = all(np.abs(eigenvalues_closed_discrete) < 1)
        stability_margin_open = 1 - np.max(np.abs(eigenvalues_open_discrete)) if is_stable_open else np.nan
        stability_margin_closed = 1 - np.max(np.abs(eigenvalues_closed_discrete)) if is_stable_closed else np.nan
        
        print(f"\n  === OPEN-LOOP (No Controller) - DISCRETE ===")
        print(f"  Eigenvalues: λ1={eigenvalues_open_discrete[0]:.6f} (|λ|={np.abs(eigenvalues_open_discrete[0]):.4f}), λ2={eigenvalues_open_discrete[1]:.6f} (|λ|={np.abs(eigenvalues_open_discrete[1]):.4f})")
        print(f"  Time Constants: τ1={time_constants_open[0]:.2f} s, τ2={time_constants_open[1]:.2f} s")
        print(f"  Dominant (slowest) τ: {dominant_tc_open:.2f} s")
        print(f"  95% Settling Time: {settle_95_open:.2f} s ({settle_95_open/60:.2f} min)")
        print(f"  Stable (|λ|<1): {'YES' if is_stable_open else 'NO'}")
        
        print(f"\n  === CLOSED-LOOP (With LQR Controller) - DISCRETE ===")
        print(f"  Eigenvalues: λ1={eigenvalues_closed_discrete[0]:.6f} (|λ|={np.abs(eigenvalues_closed_discrete[0]):.4f}), λ2={eigenvalues_closed_discrete[1]:.6f} (|λ|={np.abs(eigenvalues_closed_discrete[1]):.4f})")
        print(f"  Time Constants: τ1={time_constants_closed[0]:.2f} s, τ2={time_constants_closed[1]:.2f} s")
        print(f"  Dominant (slowest) τ: {dominant_tc_closed:.2f} s")
        print(f"  95% Settling Time: {settle_95_closed:.2f} s ({settle_95_closed/60:.2f} min)")
        print(f"  Stable (|λ|<1): {'YES' if is_stable_closed else 'NO'}")
        
        print(f"\n  === PERFORMANCE IMPROVEMENT ===")
        speedup = dominant_tc_open / dominant_tc_closed if dominant_tc_closed > 0 else np.inf
        print(f"  Response speedup: {speedup:.2f}x faster with controller")
        print(f"  Settling time reduction: {settle_95_open - settle_95_closed:.2f} s ({(settle_95_open - settle_95_closed)/60:.2f} min)")
        
        print(f"\n  === APPROXIMATE (Single-Tank Model) ===")
        print(f"  τ1 (Tank 1 only): {tau1_approx:.2f} s")
        print(f"  τ2 (Tank 2 only): {tau2_approx:.2f} s")
        
        # Store results
        results.append({
            'setpoint': setpoint,
            'h1_eq': h1_eq,
            'h2_eq': h2_eq,
            'u_eq': u_eq,
            # Open-loop eigenvalues (discrete)
            'open_eigenvalue_1_real': float(np.real(eigenvalues_open_discrete[0])),
            'open_eigenvalue_1_imag': float(np.imag(eigenvalues_open_discrete[0])),
            'open_eigenvalue_1_mag': float(np.abs(eigenvalues_open_discrete[0])),
            'open_eigenvalue_2_real': float(np.real(eigenvalues_open_discrete[1])),
            'open_eigenvalue_2_imag': float(np.imag(eigenvalues_open_discrete[1])),
            'open_eigenvalue_2_mag': float(np.abs(eigenvalues_open_discrete[1])),
            # Closed-loop eigenvalues (discrete)
            'closed_eigenvalue_1_real': float(np.real(eigenvalues_closed_discrete[0])),
            'closed_eigenvalue_1_imag': float(np.imag(eigenvalues_closed_discrete[0])),
            'closed_eigenvalue_1_mag': float(np.abs(eigenvalues_closed_discrete[0])),
            'closed_eigenvalue_2_real': float(np.real(eigenvalues_closed_discrete[1])),
            'closed_eigenvalue_2_imag': float(np.imag(eigenvalues_closed_discrete[1])),
            'closed_eigenvalue_2_mag': float(np.abs(eigenvalues_closed_discrete[1])),
            # Open-loop time constants
            'open_time_constant_1': float(time_constants_open[0]) if time_constants_open[0] != np.inf else np.nan,
            'open_time_constant_2': float(time_constants_open[1]) if time_constants_open[1] != np.inf else np.nan,
            'open_dominant_time_constant': dominant_tc_open if dominant_tc_open != np.inf else np.nan,
            'open_settling_time_95_percent': settle_95_open if settle_95_open != np.inf else np.nan,
            'open_settling_time_98_percent': settle_98_open if settle_98_open != np.inf else np.nan,
            # Closed-loop time constants
            'closed_time_constant_1': float(time_constants_closed[0]) if time_constants_closed[0] != np.inf else np.nan,
            'closed_time_constant_2': float(time_constants_closed[1]) if time_constants_closed[1] != np.inf else np.nan,
            'closed_dominant_time_constant': dominant_tc_closed if dominant_tc_closed != np.inf else np.nan,
            'closed_settling_time_95_percent': settle_95_closed if settle_95_closed != np.inf else np.nan,
            'closed_settling_time_98_percent': settle_98_closed if settle_98_closed != np.inf else np.nan,
            # Approximate time constants
            'tau1_approximate': tau1_approx,
            'tau2_approximate': tau2_approx,
            # Stability
            'open_stable': is_stable_open,
            'closed_stable': is_stable_closed,
            'open_stability_margin': stability_margin_open,
            'closed_stability_margin': stability_margin_closed,
            # Performance metrics
            'speedup_factor': speedup if speedup != np.inf else np.nan,
        })
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Save results
    df.to_csv('time_constant_results.csv', index=False)
    print(f"\nResults saved to: time_constant_results.csv")
    
    # Print summary statistics
    print("\n" + "="*70)
    print("SUMMARY STATISTICS")
    print("="*70)
    
    all_stable_open = df['open_stable'].all()
    all_stable_closed = df['closed_stable'].all()
    print(f"\nTotal setpoints analyzed: {len(df)}")
    print(f"All setpoints stable (open-loop): {'YES' if all_stable_open else 'NO'}")
    print(f"All setpoints stable (closed-loop): {'YES' if all_stable_closed else 'NO'}")
    
    if all_stable_open:
        print(f"\n--- OPEN-LOOP (No Controller) ---")
        print(f"  Dominant Time Constant:")
        print(f"    Minimum: {df['open_dominant_time_constant'].min():.2f} s at setpoint {df.loc[df['open_dominant_time_constant'].idxmin(), 'setpoint']:.1f} inches")
        print(f"    Maximum: {df['open_dominant_time_constant'].max():.2f} s at setpoint {df.loc[df['open_dominant_time_constant'].idxmax(), 'setpoint']:.1f} inches")
        print(f"    Mean:    {df['open_dominant_time_constant'].mean():.2f} s")
        print(f"    Median:  {df['open_dominant_time_constant'].median():.2f} s")
        
        print(f"\n  95% Settling Time:")
        print(f"    Minimum: {df['open_settling_time_95_percent'].min():.2f} s ({df['open_settling_time_95_percent'].min()/60:.2f} min)")
        print(f"    Maximum: {df['open_settling_time_95_percent'].max():.2f} s ({df['open_settling_time_95_percent'].max()/60:.2f} min)")
        print(f"    Mean:    {df['open_settling_time_95_percent'].mean():.2f} s ({df['open_settling_time_95_percent'].mean()/60:.2f} min)")
    
    if all_stable_closed:
        print(f"\n--- CLOSED-LOOP (With LQR Controller) ---")
        print(f"  Dominant Time Constant:")
        print(f"    Minimum: {df['closed_dominant_time_constant'].min():.2f} s at setpoint {df.loc[df['closed_dominant_time_constant'].idxmin(), 'setpoint']:.1f} inches")
        print(f"    Maximum: {df['closed_dominant_time_constant'].max():.2f} s at setpoint {df.loc[df['closed_dominant_time_constant'].idxmax(), 'setpoint']:.1f} inches")
        print(f"    Mean:    {df['closed_dominant_time_constant'].mean():.2f} s")
        print(f"    Median:  {df['closed_dominant_time_constant'].median():.2f} s")
        
        print(f"\n  95% Settling Time:")
        print(f"    Minimum: {df['closed_settling_time_95_percent'].min():.2f} s ({df['closed_settling_time_95_percent'].min()/60:.2f} min)")
        print(f"    Maximum: {df['closed_settling_time_95_percent'].max():.2f} s ({df['closed_settling_time_95_percent'].max()/60:.2f} min)")
        print(f"    Mean:    {df['closed_settling_time_95_percent'].mean():.2f} s ({df['closed_settling_time_95_percent'].mean()/60:.2f} min)")
    
    if all_stable_open and all_stable_closed:
        print(f"\n--- CONTROLLER PERFORMANCE IMPROVEMENT ---")
        mean_speedup = df['speedup_factor'].mean()
        print(f"  Average response speedup: {mean_speedup:.2f}x faster")
        mean_time_reduction = (df['open_settling_time_95_percent'] - df['closed_settling_time_95_percent']).mean()
        print(f"  Average settling time reduction: {mean_time_reduction:.2f} s ({mean_time_reduction/60:.2f} min)")
        pct_improvement = ((df['open_dominant_time_constant'] - df['closed_dominant_time_constant']) / df['open_dominant_time_constant'] * 100).mean()
        print(f"  Average percentage improvement: {pct_improvement:.1f}%")
    
    # Generate visualizations
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS...")
    print("="*70)
    
    create_time_constant_plots(df)
    
    # Final interpretation
    print("\n" + "="*70)
    print("INTERPRETATION")
    print("="*70)
    print(f"""
The time constants characterize how quickly the cascaded tanks system
responds to disturbances or setpoint changes.

DISCRETE-TIME ANALYSIS (Δt = {TIME_STEP}s):
- Eigenvalues are computed from the discretized system: Ad = I + A*dt
- Stability requires |λ| < 1 (eigenvalues inside the unit circle)
- Time constants computed from discrete eigenvalues: τ = -dt / ln(|λ|)

KEY METRICS:
- τ1, τ2: Individual modal time constants (two modes due to 2-state system)
- τ_dominant: The largest (slowest) time constant governs overall response
- Settling time: Time to reach within 95% or 98% of final value

OPEN-LOOP vs CLOSED-LOOP:
- OPEN-LOOP: Natural system dynamics without controller (baseline)
- CLOSED-LOOP: Dynamics with LQR feedback controller active
- Controller typically speeds up response and improves stability

PHYSICAL MEANING:
- Small time constant → Fast response, quick convergence
- Large time constant → Slow response, sluggish dynamics
- Settling time ≈ 3×τ_dominant (95%) or 4×τ_dominant (98%)

DESIGN IMPLICATIONS:
- MPC sampling time ({TIME_STEP}s) should be shorter than dominant time constant
- Prediction horizon should cover several time constants
- Controller effectiveness shown by comparing open-loop vs closed-loop
- Larger time constants at certain setpoints may require different tuning
- Discrete-time analysis is appropriate for sampled-data control systems
    """)
    print("="*70 + "\n")


def create_time_constant_plots(df):
    """Generate publication-quality visualizations of time constant analysis."""
    
    fig = plt.figure(figsize=(18, 14))
    
    # ============================================================
    # Plot 1: Time Constants Comparison (Open-Loop vs Closed-Loop)
    # ============================================================
    ax1 = plt.subplot(3, 3, 1)
    
    ax1.plot(df['setpoint'], df['open_dominant_time_constant'], 
             '-', linewidth=2.5, marker='o', markersize=6, label='Open-Loop')
    ax1.plot(df['setpoint'], df['closed_dominant_time_constant'], 
             '-', linewidth=2.5, marker='s', markersize=6, label='Closed-Loop (w/ LQR)')
    
    ax1.set_xlabel('Setpoint (inches)', fontsize=10)
    ax1.set_ylabel('Dominant Time Constant (s)', fontsize=10)
    ax1.set_title('Dominant Time Constants: Open vs Closed Loop', fontsize=11, fontweight='bold')
    ax1.legend(fontsize=9, loc='best')
    ax1.grid(True, alpha=0.3)
    
    # ============================================================
    # Plot 2: Settling Times Comparison
    # ============================================================
    ax2 = plt.subplot(3, 3, 2)
    
    ax2.plot(df['setpoint'], df['open_settling_time_95_percent'] / 60, 
             '-', linewidth=2.5, marker='o', markersize=6, label='Open-Loop')
    ax2.plot(df['setpoint'], df['closed_settling_time_95_percent'] / 60, 
             '-', linewidth=2.5, marker='s', markersize=6, label='Closed-Loop (w/ LQR)')
    
    ax2.set_xlabel('Setpoint (inches)', fontsize=10)
    ax2.set_ylabel('95% Settling Time (min)', fontsize=10)
    ax2.set_title('Settling Times: Open vs Closed Loop', fontsize=11, fontweight='bold')
    ax2.legend(fontsize=9, loc='best')
    ax2.grid(True, alpha=0.3)
    
    # ============================================================
    # Plot 3: Speedup Factor
    # ============================================================
    ax3 = plt.subplot(3, 3, 3)
    
    ax3.plot(df['setpoint'], df['speedup_factor'], 
             '-', linewidth=2.5, marker='^', markersize=6)
    ax3.axhline(y=1, color='k', linestyle='--', linewidth=1, alpha=0.5, label='No Improvement')
    
    ax3.set_xlabel('Setpoint (inches)', fontsize=10)
    ax3.set_ylabel('Response Speedup Factor', fontsize=10)
    ax3.set_title('Controller Performance (Closed/Open)', fontsize=11, fontweight='bold')
    ax3.legend(fontsize=9, loc='best')
    ax3.grid(True, alpha=0.3)
    
    mean_speedup = df['speedup_factor'].mean()
    ax3.text(0.05, 0.95, f'Mean: {mean_speedup:.2f}x faster',
             transform=ax3.transAxes, fontsize=9,
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    # ============================================================
    # Plot 4: Open-Loop Individual Time Constants
    # ============================================================
    ax4 = plt.subplot(3, 3, 4)
    
    ax4.plot(df['setpoint'], df['open_time_constant_1'], 
             '-', linewidth=2, marker='o', markersize=5, label='Fast Mode (≈ Tank 1 pole)')
    ax4.plot(df['setpoint'], df['open_time_constant_2'], 
             '-', linewidth=2, marker='s', markersize=5, label='Slow Mode (≈ Tank 2 pole)')
    ax4.plot(df['setpoint'], df['open_dominant_time_constant'], 
             '--', linewidth=2, marker='^', markersize=5, label='τ_dominant (= Slow Mode)')
    
    ax4.set_xlabel('Setpoint (inches)', fontsize=10)
    ax4.set_ylabel('Time Constant (s)', fontsize=10)
    ax4.set_title('OPEN-LOOP: Individual Time Constants', fontsize=11, fontweight='bold')
    ax4.legend(fontsize=8, loc='best')
    ax4.grid(True, alpha=0.3)
    
    # ============================================================
    # Plot 5: Closed-Loop Individual Time Constants
    # ============================================================
    ax5 = plt.subplot(3, 3, 5)
    
    ax5.plot(df['setpoint'], df['closed_time_constant_1'], 
             '-', linewidth=2, marker='o', markersize=5, label='Fast Mode (modes coupled by feedback)')
    ax5.plot(df['setpoint'], df['closed_time_constant_2'], 
             '-', linewidth=2, marker='s', markersize=5, label='Slow Mode (modes coupled by feedback)')
    ax5.plot(df['setpoint'], df['closed_dominant_time_constant'], 
             '--', linewidth=2, marker='^', markersize=5, label='τ_dominant (= Slow Mode)')
    
    ax5.set_xlabel('Setpoint (inches)', fontsize=10)
    ax5.set_ylabel('Time Constant (s)', fontsize=10)
    ax5.set_title('CLOSED-LOOP: Individual Time Constants', fontsize=11, fontweight='bold')
    ax5.legend(fontsize=8, loc='best')
    ax5.grid(True, alpha=0.3)
    
    # ============================================================
    # Plot 6: Time Constant Ratios (Mode Separation)
    # ============================================================
    ax6 = plt.subplot(3, 3, 6)
    
    # Ratio > 1 always since time constants are sorted (slow / fast)
    tc_ratio_open = df['open_time_constant_2'] / df['open_time_constant_1']
    tcp_ratio_closed = df['closed_time_constant_2'] / df['closed_time_constant_1']
    
    ax6.plot(df['setpoint'], tc_ratio_open, 
             '-', linewidth=2, marker='o', markersize=5, label='Open-Loop')
    ax6.plot(df['setpoint'], tcp_ratio_closed, 
             '-', linewidth=2, marker='s', markersize=5, label='Closed-Loop')
    ax6.axhline(y=1, color='k', linestyle='--', linewidth=1, alpha=0.5, label='No Separation')
    
    ax6.set_xlabel('Setpoint (inches)', fontsize=10)
    ax6.set_ylabel('Slow Mode τ / Fast Mode τ', fontsize=10)
    ax6.set_title('Time Constant Ratio (Mode Separation)', fontsize=11, fontweight='bold')
    ax6.legend(fontsize=8, loc='best')
    ax6.grid(True, alpha=0.3)
    
    # ============================================================
    # Plot 7: Open-Loop Eigenvalues (Magnitudes)
    # ============================================================
    ax7 = plt.subplot(3, 3, 7)
    
    ax7.plot(df['setpoint'], df['open_eigenvalue_1_mag'], 
             '-', linewidth=2, marker='o', markersize=5, label='|λ_fast| (≈ Tank 1 pole)')
    ax7.plot(df['setpoint'], df['open_eigenvalue_2_mag'], 
             '-', linewidth=2, marker='s', markersize=5, label='|λ_slow| (≈ Tank 2 pole)')
    
    ax7.axhline(y=1, color='k', linestyle=':', linewidth=1.5, alpha=0.7, label='Unit Circle')
    ax7.fill_between(df['setpoint'], 0, 1, alpha=0.1, color='green', label='Stable Region')
    
    ax7.set_xlabel('Setpoint (inches)', fontsize=10)
    ax7.set_ylabel('Eigenvalue Magnitude', fontsize=10)
    ax7.set_title('OPEN-LOOP: Discrete Eigenvalue Magnitudes', fontsize=11, fontweight='bold')
    ax7.legend(fontsize=8, loc='best')
    ax7.grid(True, alpha=0.3)
    
    # ============================================================
    # Plot 8: Closed-Loop Eigenvalues (Magnitudes)
    # ============================================================
    ax8 = plt.subplot(3, 3, 8)
    
    ax8.plot(df['setpoint'], df['closed_eigenvalue_1_mag'], 
             '-', linewidth=2, marker='o', markersize=5, label='|λ_fast| (coupled modes)')
    ax8.plot(df['setpoint'], df['closed_eigenvalue_2_mag'], 
             '-', linewidth=2, marker='s', markersize=5, label='|λ_slow| (coupled modes)')
    
    ax8.axhline(y=1, color='k', linestyle=':', linewidth=1.5, alpha=0.7, label='Unit Circle')
    ax8.fill_between(df['setpoint'], 0, 1, alpha=0.1, color='green', label='Stable Region')
    
    ax8.set_xlabel('Setpoint (inches)', fontsize=10)
    ax8.set_ylabel('Eigenvalue Magnitude', fontsize=10)
    ax8.set_title('CLOSED-LOOP: Discrete Eigenvalue Magnitudes', fontsize=11, fontweight='bold')
    ax8.legend(fontsize=8, loc='best')
    ax8.grid(True, alpha=0.3)
    
    # ============================================================
    # Plot 9: Eigenvalues in Complex Plane (Comparison)
    # ============================================================
    ax9 = plt.subplot(3, 3, 9)
    
    # Draw unit circle
    theta = np.linspace(0, 2*np.pi, 200)
    ax9.plot(np.cos(theta), np.sin(theta), 'k--', linewidth=1.5, label='Unit Circle', zorder=5)
    ax9.axvline(x=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
    ax9.axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
    
    # Shade stable region (inside unit circle)
    circle = plt.Circle((0, 0), 1, alpha=0.15, color='green', zorder=0)
    ax9.add_patch(circle)
    
    # Open-loop eigenvalues
    ax9.scatter(df['open_eigenvalue_1_real'], df['open_eigenvalue_1_imag'],
               c=df['setpoint'], cmap='viridis', s=80, marker='o',
               edgecolors='k', linewidths=0.5, label='Open λ_fast (≈Tank1)', alpha=0.7, zorder=3)
    ax9.scatter(df['open_eigenvalue_2_real'], df['open_eigenvalue_2_imag'],
               c=df['setpoint'], cmap='viridis', s=80, marker='s',
               edgecolors='k', linewidths=0.5, label='Open λ_slow (≈Tank2)', alpha=0.7, zorder=3)
    
    # Closed-loop eigenvalues
    scatter_c = ax9.scatter(df['closed_eigenvalue_1_real'], df['closed_eigenvalue_1_imag'],
               c=df['setpoint'], cmap='viridis', s=80, marker='^',
               edgecolors='k', linewidths=0.5, label='Closed λ_fast', alpha=0.7, zorder=3)
    ax9.scatter(df['closed_eigenvalue_2_real'], df['closed_eigenvalue_2_imag'],
               c=df['setpoint'], cmap='viridis', s=80, marker='v',
               edgecolors='k', linewidths=0.5, label='Closed λ_slow', alpha=0.7, zorder=3)
    
    # Set square aspect ratio for proper circle
    all_real = np.concatenate([df['open_eigenvalue_1_real'], df['open_eigenvalue_2_real'],
                                df['closed_eigenvalue_1_real'], df['closed_eigenvalue_2_real']])
    all_imag = np.concatenate([df['open_eigenvalue_1_imag'], df['open_eigenvalue_2_imag'],
                                df['closed_eigenvalue_1_imag'], df['closed_eigenvalue_2_imag']])
    max_extent = max(abs(all_real).max(), abs(all_imag).max(), 1.2)
    ax9.set_xlim([-max_extent, max_extent])
    ax9.set_ylim([-max_extent, max_extent])
    ax9.set_aspect('equal', adjustable='box')
    
    ax9.set_xlabel('Real Part', fontsize=10)
    ax9.set_ylabel('Imaginary Part', fontsize=10)
    ax9.set_title('Discrete-Time Eigenvalue Locations', fontsize=11, fontweight='bold')
    ax9.legend(fontsize=7, loc='best', ncol=2)
    ax9.grid(True, alpha=0.3)
    
    cbar = plt.colorbar(scatter_c, ax=ax9)
    cbar.set_label('Setpoint (in)', fontsize=9)
    
    # ============================================================
    # Save figure
    # ============================================================
    plt.suptitle(f'Discrete-Time Time Constant Analysis (Δt={TIME_STEP}s): Open vs Closed Loop',
                fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig('b_time_constant_analysis.png', dpi=300, bbox_inches='tight')
    print("Saved: b_time_constant_analysis.png")
    
    # ============================================================
    # Create second figure: Publication-quality summary (4 panels)
    # ============================================================
    fig2, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(2, 2, figsize=(14, 10))
    
    # Panel A: Dominant Time Constants Comparison
    ax_a.plot(df['setpoint'], df['open_dominant_time_constant'], 
             '-', linewidth=3, marker='o', markersize=8, markeredgewidth=1.5, 
             markeredgecolor='k', label='Open-Loop')
    ax_a.plot(df['setpoint'], df['closed_dominant_time_constant'], 
             '-', linewidth=3, marker='s', markersize=8, markeredgewidth=1.5,
             markeredgecolor='k', label='Closed-Loop')
    ax_a.fill_between(df['setpoint'], df['open_dominant_time_constant'], 
                     df['closed_dominant_time_constant'], alpha=0.2, color='green',
                     label='Improvement Region')
    ax_a.set_xlabel('Setpoint (inches)', fontsize=12, fontweight='bold')
    ax_a.set_ylabel('Dominant Time Constant (s)', fontsize=12, fontweight='bold')
    ax_a.set_title('(A) System Response Speed', fontsize=13, fontweight='bold')
    ax_a.legend(fontsize=10, loc='best')
    ax_a.grid(True, alpha=0.3)
    ax_a.tick_params(labelsize=11)
    
    # Panel B: Settling Times Comparison
    ax_b.plot(df['setpoint'], df['open_settling_time_95_percent'], 
             '-', linewidth=3, marker='o', markersize=8, markeredgewidth=1.5,
             markeredgecolor='k', label='Open-Loop')
    ax_b.plot(df['setpoint'], df['closed_settling_time_95_percent'], 
             '-', linewidth=3, marker='s', markersize=8, markeredgewidth=1.5,
             markeredgecolor='k', label='Closed-Loop')
    ax_b.fill_between(df['setpoint'], df['open_settling_time_95_percent'], 
                     df['closed_settling_time_95_percent'], alpha=0.2, color='green',
                     label='Time Saved')
    ax_b.set_xlabel('Setpoint (inches)', fontsize=12, fontweight='bold')
    ax_b.set_ylabel('95% Settling Time (s)', fontsize=12, fontweight='bold')
    ax_b.set_title('(B) Time to Reach Steady State', fontsize=13, fontweight='bold')
    ax_b.legend(fontsize=10, loc='best')
    ax_b.grid(True, alpha=0.3)
    ax_b.tick_params(labelsize=11)
    
    # Panel C: Controller Performance Improvement
    ax_c.plot(df['setpoint'], df['speedup_factor'], 
             '-', linewidth=3, marker='^', markersize=9, markeredgewidth=1.5,
             markeredgecolor='k')
    ax_c.axhline(y=1, color='k', linestyle='--', linewidth=2, alpha=0.5)
    ax_c.fill_between(df['setpoint'], 1, df['speedup_factor'], 
                     where=(df['speedup_factor'] >= 1), alpha=0.2, color='green')
    ax_c.set_xlabel('Setpoint (inches)', fontsize=12, fontweight='bold')
    ax_c.set_ylabel('Response Speedup Factor', fontsize=12, fontweight='bold')
    ax_c.set_title('(C) Controller Performance Factor', fontsize=13, fontweight='bold')
    ax_c.grid(True, alpha=0.3)
    ax_c.tick_params(labelsize=11)
    
    mean_speedup = df['speedup_factor'].mean()
    ax_c.text(0.5, 0.95, f'Mean: {mean_speedup:.2f}x faster with controller',
             transform=ax_c.transAxes, fontsize=11, ha='center',
             verticalalignment='top', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.7))
    
    # Panel D: Eigenvalue locations comparison
    # Draw unit circle
    theta = np.linspace(0, 2*np.pi, 200)
    ax_d.plot(np.cos(theta), np.sin(theta), 'k--', linewidth=2, label='Unit Circle', zorder=5)
    ax_d.axvline(x=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
    ax_d.axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
    
    # Shade stable region (inside unit circle)
    circle_d = plt.Circle((0, 0), 1, alpha=0.15, color='green', zorder=0)
    ax_d.add_patch(circle_d)
    
    # Open-loop
    ax_d.scatter(df['open_eigenvalue_1_real'], df['open_eigenvalue_1_imag'],
                c=df['setpoint'], cmap='viridis', s=120, marker='o',
                edgecolors='k', linewidths=1.5, label='Open λ_fast (≈Tank1)', alpha=0.7, zorder=3)
    ax_d.scatter(df['open_eigenvalue_2_real'], df['open_eigenvalue_2_imag'],
                c=df['setpoint'], cmap='viridis', s=120, marker='D',
                edgecolors='k', linewidths=1.5, label='Open λ_slow (≈Tank2)', alpha=0.7, zorder=3)
    
    # Closed-loop
    scatter_d = ax_d.scatter(df['closed_eigenvalue_1_real'], df['closed_eigenvalue_1_imag'],
                c=df['setpoint'], cmap='viridis', s=120, marker='s',
                edgecolors='k', linewidths=1.5, label='Closed λ_fast', alpha=0.7, zorder=3)
    ax_d.scatter(df['closed_eigenvalue_2_real'], df['closed_eigenvalue_2_imag'],
                c=df['setpoint'], cmap='viridis', s=120, marker='^',
                edgecolors='k', linewidths=1.5, label='Closed λ_slow', alpha=0.7, zorder=3)
    
    # Set square aspect ratio for proper circle
    all_real = np.concatenate([df['open_eigenvalue_1_real'], df['open_eigenvalue_2_real'],
                                df['closed_eigenvalue_1_real'], df['closed_eigenvalue_2_real']])
    all_imag = np.concatenate([df['open_eigenvalue_1_imag'], df['open_eigenvalue_2_imag'],
                                df['closed_eigenvalue_1_imag'], df['closed_eigenvalue_2_imag']])
    max_extent = max(abs(all_real).max(), abs(all_imag).max(), 1.2)
    ax_d.set_xlim([-max_extent, max_extent])
    ax_d.set_ylim([-max_extent, max_extent])
    ax_d.set_aspect('equal', adjustable='box')
    
    ax_d.set_xlabel('Real Part', fontsize=12, fontweight='bold')
    ax_d.set_ylabel('Imaginary Part', fontsize=12, fontweight='bold')
    ax_d.set_title('(D) Discrete-Time Eigenvalue Locations', fontsize=13, fontweight='bold')
    ax_d.legend(fontsize=10, loc='best')
    ax_d.grid(True, alpha=0.3)
    ax_d.tick_params(labelsize=11)
    
    cbar = plt.colorbar(scatter_d, ax=ax_d)
    cbar.set_label('Setpoint (inches)', fontsize=11, fontweight='bold')
    
    plt.suptitle(f'Discrete-Time Time Constant Analysis (Δt={TIME_STEP}s): Physical System',
                fontsize=15, fontweight='bold', y=0.995)
    
    plt.tight_layout()
    plt.savefig('b_time_constant_summary.png', dpi=300, bbox_inches='tight')
    print("Saved: b_time_constant_summary.png")
    
    # plt.show()
    # print("\nAll visualizations generated successfully!")


if __name__ == "__main__":
    main()
