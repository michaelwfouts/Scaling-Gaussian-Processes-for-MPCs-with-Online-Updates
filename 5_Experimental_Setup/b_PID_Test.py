import serial # pyserial
import pandas as pd
import time
from datetime import datetime
import helper_functions as hf

# --- Configuration Parameters ---
SERIAL_PORT = 'COM3'  # Adjust the port as needed
BAUD_RATE = 9600
INITIAL_PWM = 255     # Initial Charging Signal to Arduino
TIME_STEP = 5         # Seconds between readings/updates
SETPOINT_DURATION_SECONDS = 600  # Duration for each setpoint phase in seconds

# Setpoint configurations (in same units as your sensor readings)
SETPOINT_1 = 407 # 10 inches
SETPOINT_2 = 606 # 20 inches
SETPOINT_3 = 705 # 25 inches
SETPOINT_4 = 506 # 15 inches
SETPOINT_5 = 307 # 5 inches
# Add more setpoints as needed

# Values from Manual Tuning
# CONTROLLER_KP = 3
# CONTROLLER_KI = 0.05
# CONTROLLER_KD = 3

# CONTROLLER_KP = 1.5
# CONTROLLER_KI = 0.03
# CONTROLLER_KD = 1.5

CONTROLLER_KP = 0.75
CONTROLLER_KI = 0.02
CONTROLLER_KD = 2

# --- PID Controller Setup ---
# Initialize controller with the first setpoint (will be updated in the loop)
Controller = hf.PIDController(Kp=CONTROLLER_KP,
                              Ki=CONTROLLER_KI,
                              Kd=CONTROLLER_KD,
                              setpoint=SETPOINT_1)

# --- Serial Connection Setup ---
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE)
except serial.SerialException as e:
    print(f"Error opening serial port {SERIAL_PORT}: {e}")
    print("Please check if the Arduino is connected and the port is correct.")
    exit()

# Initialize an empty DataFrame to store collected data
# Added 'Setpoint' column to the DataFrame
data = pd.DataFrame(columns=['Timestamp', 'Setpoint', 'PWM Value', 'Height Tank 1', 'Height Tank 2'])

# Define setpoint phases
setpoint_phases = [
    (SETPOINT_1, "Setpoint 1"),
    (SETPOINT_2, "Setpoint 2"),
    # (SETPOINT_3, "Setpoint 3"),
    # (SETPOINT_4, "Setpoint 4"),
    # (SETPOINT_5, "Setpoint 5"),
    # Add or remove setpoint phases as needed
]

# Initialize variables
height_tank_2 = None # Value set here to ensure value is properly read from Arduino
height_tank_1 = None
height_tank_2_prev = None  # Track previous height for truncation correction

print("Starting PID control loop...")

# --- Control Loop ---
try:
    for target_setpoint, setpoint_name in setpoint_phases:
        
        # Update controller setpoint
        Controller.update_setpoint(target_setpoint)
        
        print(f"\n--- 🎯 Activating {setpoint_name} (setpoint: {target_setpoint}) for {SETPOINT_DURATION_SECONDS} seconds ---")
        
        # Calculate total iterations for this setpoint phase
        total_iterations = int(SETPOINT_DURATION_SECONDS / TIME_STEP)
        phase_start_time = time.time()
        
        for i in range(total_iterations):
            # Check if phase duration has been exceeded (with some tolerance for serial delays)
            elapsed_in_phase = time.time() - phase_start_time
            if elapsed_in_phase > SETPOINT_DURATION_SECONDS:
                print(f"Setpoint phase duration reached. Moving to next setpoint...")
                break
            
            # Record the start time for this iteration to account for computational time
            iteration_start_time = time.time()
            
            height_tank_2, height_tank_1 = hf.read_from_serial(ser)

            height_tank_2 = hf.correct_truncated_sensor_value(height_tank_2, height_tank_2_prev)

            if height_tank_2 is not None:
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

                # Calculate the new PWM value
                new_pwm_value = Controller.update(height_tank_2, TIME_STEP)
                new_pwm_value = hf.linearize_pwm_to_cv(new_pwm_value)

                # Create a new DataFrame row for the current record, including the setpoint and the new PWM value
                new_data = pd.DataFrame([{
                    'Timestamp': timestamp,
                    'Setpoint': target_setpoint,  # Current phase setpoint
                    'PWM Value': new_pwm_value,
                    'Height Tank 1': height_tank_1,
                    'Height Tank 2': height_tank_2
                }])

                # Concatenate the new data with the existing DataFrame
                data = pd.concat([data, new_data], ignore_index=True)

                # Print statement now includes the current setpoint
                print(f"Recorded: {timestamp} - Setpoint: {target_setpoint}, PWM: {new_pwm_value}, Height Tank 1: {height_tank_1}, Height Tank 2: {height_tank_2}")

                # Send the new PWM value to the Arduino
                hf.send_pwm_value(ser, new_pwm_value)

                # Sleep for only the remaining time to maintain TIME_STEP interval
                # This accounts for the computational time already spent in this iteration
                elapsed_iteration_time = time.time() - iteration_start_time
                remaining_sleep_time = TIME_STEP - elapsed_iteration_time
                if remaining_sleep_time > 0:
                    time.sleep(remaining_sleep_time)

                # Save current height as previous for the next iteration's correction
                height_tank_2_prev = height_tank_2

                # Reset height_tank_2 to None for the next read cycle, ensuring a fresh read
                height_tank_2 = None
            else:
                print("Failed to read valid data from Arduino. Retrying...")
                time.sleep(1) # Short delay before retrying read

except KeyboardInterrupt:
    print("\nProgram interrupted by user.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")
finally:
    hf.send_pwm_value(ser, 0)  # Ensure the control valve is fully closed
    ser.close()  # Close the serial port
    # Ensure the directory exists or handle the error
    try:
        # Save csv with timestamp to avoid overwriting
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        data.to_csv(f'pid_data_{timestamp}.csv', index=False)
        print(f"Data collected and saved to 'pid_data_{timestamp}.csv'.")
    except Exception as e:
        print(f"Error saving data to CSV: {e}")