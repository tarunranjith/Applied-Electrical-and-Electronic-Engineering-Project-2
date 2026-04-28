import RPi.GPIO as GPIO
import time

# =============================================================================
# GPIO PIN CONFIGURATION
# =============================================================================
ENA = 18  # PWM for left motor
IN1 = 11  # Left motor direction pin 1
IN2 = 16  # Left motor direction pin 2

ENB = 40  # PWM for right motor
IN3 = 36  # Right motor direction pin 1
IN4 = 38  # Right motor direction pin 2

# =============================================================================
# CONFIGURATION
# =============================================================================
DEFAULT_SPEED = 65
TURN_SPEED = 65
PWM_FREQUENCY = 1000

# Calibration: At speed 65, 3 seconds = 360 degrees
# So 1 degree = 3/360 = 0.00833 seconds
CALIBRATION_SPEED = 65
TIME_FOR_360_DEGREES = 3.0  # seconds at CALIBRATION_SPEED

# =============================================================================
# GLOBAL VARIABLES
# =============================================================================
pwm_a = None
pwm_b = None


def setup():
    """Initialize GPIO pins and PWM for motor control."""
    global pwm_a, pwm_b
    
    GPIO.setmode(GPIO.BOARD)
    GPIO.setwarnings(False)
    
    pins = [ENA, IN1, IN2, ENB, IN3, IN4]
    GPIO.setup(pins, GPIO.OUT)
    
    pwm_a = GPIO.PWM(ENA, PWM_FREQUENCY)
    pwm_b = GPIO.PWM(ENB, PWM_FREQUENCY)
    
    pwm_a.start(0)
    pwm_b.start(0)
    
    print("Robot initialized successfully.\n")


def cleanup():
    """Clean up GPIO resources."""
    stop()
    GPIO.cleanup()
    print("GPIO cleaned up.")


def _clamp_speed(speed):
    """Clamp speed value to valid range (0-100)."""
    return max(0, min(100, speed))


# =============================================================================
# MOVEMENT FUNCTIONS
# =============================================================================

def stop():
    """Stop all motors."""
    GPIO.output([IN1, IN2, IN3, IN4], GPIO.LOW)
    pwm_a.ChangeDutyCycle(0)
    pwm_b.ChangeDutyCycle(0)


def move_forward(speed, duration=2):
    """Move forward at specified speed."""
    speed = _clamp_speed(speed)
    
    GPIO.output(IN1, GPIO.LOW)
    GPIO.output(IN2, GPIO.HIGH)
    GPIO.output(IN3, GPIO.LOW)
    GPIO.output(IN4, GPIO.HIGH)
    
    pwm_a.ChangeDutyCycle(speed)
    pwm_b.ChangeDutyCycle(speed)
    
    time.sleep(duration)
    stop()


def move_backward(speed, duration=2):
    """Move backward at specified speed."""
    speed = _clamp_speed(speed)
    
    GPIO.output(IN1, GPIO.HIGH)
    GPIO.output(IN2, GPIO.LOW)
    GPIO.output(IN3, GPIO.HIGH)
    GPIO.output(IN4, GPIO.LOW)
    
    pwm_a.ChangeDutyCycle(speed)
    pwm_b.ChangeDutyCycle(speed)
    
    time.sleep(duration)
    stop()


def calculate_turn_time(angle):
    """
    Based on calibration: 3 seconds = 360 degrees at speed 65
    """
    time_per_degree = TIME_FOR_360_DEGREES / 360.0  # 0.00833 seconds per degree
    return time_per_degree * abs(angle)


def turn_left(angle):
    """Turn left by specified angle in degrees."""
    turn_time = calculate_turn_time(angle)
    
    # Left motor backward, right motor forward
    GPIO.output(IN1, GPIO.LOW)
    GPIO.output(IN2, GPIO.HIGH)
    GPIO.output(IN3, GPIO.HIGH)
    GPIO.output(IN4, GPIO.LOW)
    
    pwm_a.ChangeDutyCycle(TURN_SPEED)
    pwm_b.ChangeDutyCycle(TURN_SPEED)
    
    time.sleep(turn_time)
    stop()


def turn_right(angle):
    """Turn right by specified angle in degrees."""
    turn_time = calculate_turn_time(angle)
    
    # Left motor forward, right motor backward
    GPIO.output(IN1, GPIO.HIGH)
    GPIO.output(IN2, GPIO.LOW)
    GPIO.output(IN3, GPIO.LOW)
    GPIO.output(IN4, GPIO.HIGH)
    
    pwm_a.ChangeDutyCycle(TURN_SPEED)
    pwm_b.ChangeDutyCycle(TURN_SPEED)
    
    time.sleep(turn_time)
    stop()


# =============================================================================
# USER INPUT FUNCTIONS
# =============================================================================

def get_speed_input():
    """Get speed input from user (0-100)."""
    while True:
        try:
            speed = int(input("Enter speed (0-100): "))
            if 0 <= speed <= 100:
                return speed
            else:
                print("Please enter a value between 0 and 100.")
        except ValueError:
            print("Invalid input. Please enter a number.")


def get_angle_input():
    """Get angle input from user."""
    while True:
        try:
            angle = int(input("Enter angle in degrees (e.g., 90, 45, 180): "))
            if angle > 0:
                return angle
            else:
                print("Please enter a positive angle.")
        except ValueError:
            print("Invalid input. Please enter a number.")


def display_menu():
    """Display the control menu."""
    print("\n" + "=" * 40)
    print("        ROBOT CONTROL MENU")
    print("=" * 40)
    print("  F - Move Forward")
    print("  B - Move Backward")
    print("  L - Turn Left")
    print("  R - Turn Right")
    print("  S - Stop")
    print("  Q - Quit")
    print("=" * 40)


def main():
    """Main interactive control loop."""
    try:
        setup()
        
        while True:
            display_menu()
            command = input("\nEnter command: ").strip().upper()
            
            if command == 'F':
                speed = get_speed_input()
                print(f"Moving forward at {speed}% speed...")
                move_forward(speed)
                print("Done.")
                
            elif command == 'B':
                speed = get_speed_input()
                print(f"Moving backward at {speed}% speed...")
                move_backward(speed)
                print("Done.")
                
            elif command == 'L':
                angle = get_angle_input()
                turn_time = calculate_turn_time(angle)
                print(f"Turning left {angle}° (time: {turn_time:.2f}s)...")
                turn_left(angle)
                print("Done.")
                
            elif command == 'R':
                angle = get_angle_input()
                turn_time = calculate_turn_time(angle)
                print(f"Turning right {angle}° (time: {turn_time:.2f}s)...")
                turn_right(angle)
                print("Done.")
                
            elif command == 'S':
                print("Stopping...")
                stop()
                print("Stopped.")
                
            elif command == 'Q':
                print("Exiting...")
                break
                
            else:
                print("Invalid command. Please try again.")
                
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    finally:
        cleanup()


if __name__ == "__main__":
    main()