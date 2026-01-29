import pandas as pd  # For data manipulation and saving to CSV
from datetime import datetime  # For timestamping data
import helper_functions as hf  # Assumed to contain PIDController and the TankSimulator class
import os

os.chdir('2_MPC_Development_and_Validation')

# --- Configuration ---
TIME_STEP = 3  # The simulated sampling time in seconds
SETPOINT_1 = 10
SETPOINT_2 = 20
SETPOINT_3 = 25
SETPOINT_4 = 15
SETPOINT_5 = 5
SETPOINT_DURATION_SECONDS = 600  # Total duration of each setpoint phase

# PID Controller parameters
KP_VALUE = 6
KI_VALUE = 0.2
KD_VALUE = 6

# New: Initial height readings for the simulator (in inches)
INITIAL_H1_INCHES = 0
INITIAL_H2_INCHES = 0
READING_DELAY_STEPS = 0

PID_DATA_LOG_PATH = 'data/pid_training_v1_2SP_with_noise.csv'

# --- Simulator Setup ---
try:
    simulator = hf.TankSimulator(
        time_step=TIME_STEP,
        initial_height_1_inches=INITIAL_H1_INCHES,
        initial_height_2_inches=INITIAL_H2_INCHES,
        reading_delay_steps=READING_DELAY_STEPS,
        noise_mean=0, noise_std=30*0.001/3
    )
    print("✅ Successfully initialized tank simulator.")
except Exception as e:
    print(f"❌ Error during simulator setup: {e}")
    exit()

# --- Data Initialization ---
data = pd.DataFrame(columns=['Timestamp', 'Current Setpoint', 'Valve Percentage', 'Height Tank 1', 'Height Tank 2'])

# --- PID Control Routine ---
print("\nStarting PID Data Collection Routine... 📈")

setpoint_phases = [
    (SETPOINT_1, "Setpoint 1"),
    (SETPOINT_2, "Setpoint 2"),
    # (SETPOINT_3, "Setpoint 3"),
    # (SETPOINT_4, "Setpoint 4"),
    # (SETPOINT_5, "Setpoint 5"),
]

# Initialize a single variable to track overall simulated time
overall_simulated_time = 0
height_tank_1 = INITIAL_H1_INCHES
height_tank_2 = INITIAL_H2_INCHES

controller = hf.PIDController(Kp=KP_VALUE, Ki=KI_VALUE, Kd=KD_VALUE, setpoint=SETPOINT_1)

try:
    for target_setpoint, setpoint_name in setpoint_phases:

        # Set setpoint
        controller.update_setpoint(target_setpoint)

        print(f"\n--- 🎯 Activating {setpoint_name} ({target_setpoint} inches) for {SETPOINT_DURATION_SECONDS} simulated seconds ---")

        # Calculate the total number of control iterations for this phase
        total_iterations = int(SETPOINT_DURATION_SECONDS / TIME_STEP)
        
        for i in range(total_iterations):
            
            # Update control signal using PID controller, based on Tank 2 height
            current_valve_percent = controller.update(height_tank_2, TIME_STEP)

            # Send the calculated valve percentage to the simulator
            simulator.set_valve_percent(current_valve_percent)

            # Record the data using the overall simulated time
            new_data_row = pd.DataFrame([{
                'Timestamp': overall_simulated_time,
                'Current Setpoint': target_setpoint,
                'Valve Percentage': current_valve_percent,
                'Height Tank 1': height_tank_1,
                'Height Tank 2': height_tank_2
            }])
            data = pd.concat([data, new_data_row], ignore_index=True)

            # Print real-time status updates, now using overall simulated time
            print(f"Simulated Time: {overall_simulated_time:.1f}s | "
                  f"Setpoint: {target_setpoint:.2f}in | Valve: {current_valve_percent:.2f}% | "
                  f"H1: {height_tank_1:.2f}in | H2: {height_tank_2:.2f}in")

            # Read current tank heights from the simulator
            # Note: The order is now h1, h2
            height_tank_1, height_tank_2 = simulator.read_heights() # Advances simulation

            # Increment the overall simulated time for each step
            overall_simulated_time += TIME_STEP

except KeyboardInterrupt:
    print("\n🛑 Program interrupted by user (Ctrl+C). Initiating data saving process...")

except Exception as e:
    print(f"\n❌ An unexpected error occurred during execution: {e}.")
    raise e

finally:
    print("🔌 Simulation finished.")

    if not data.empty:
        # Create a final CSV file
        data.to_csv(PID_DATA_LOG_PATH, index=False)
        print(f"📊 All collected PID training data successfully saved.")
        print(f"Total {len(data)} records saved.")
    else:
        print("🤷 No data was collected during the routine, so no CSV file was created.")