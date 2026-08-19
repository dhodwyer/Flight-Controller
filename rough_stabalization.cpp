#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <ESP32Servo.h>

// Hardware instances
Adafruit_MPU6050 mpu;
Servo stabilizationServo;

// Pin definitions
const int SERVO_PIN = 18;

// PID Gains (Tune these values for your specific frame)
float Kp = 1.2;
float Ki = 0.05;
float Kd = 0.15;

// PID Variables
float setpoint = 0.0;     // Target angle in degrees (0 = level)
float error = 0.0;
float lastError = 0.0;
float integral = 0.0;
float derivative = 0.0;
float output = 0.0;

// Timing variables
unsigned long lastTime = 0;

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22); // SDA = 21, SCL = 22

  // Initialize Servo
  stabilizationServo.attach(SERVO_PIN);
  stabilizationServo.write(90); // Center servo at start

  // Initialize MPU6050
  if (!mpu.begin()) {
    Serial.println("Failed to find MPU6050 chip!");
    while (1) { delay(10); }
  }
  
  // Set sensor ranges
  mpu.setAccelerometerRange(MPU6050_RANGE_4_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);

  lastTime = millis();
}

void loop() {
  // Calculate delta time (dt) in seconds
  unsigned long now = millis();
  float dt = (now - lastTime) / 1000.0;
  if (dt <= 0) return; // Prevent division by zero
  lastTime = now;

  // Read MPU6050 sensor data
  sensors_event_t a, g, temp;
  mpu.getEvent(&a, &g, &temp);

  // Calculate current pitch angle using accelerometer (in degrees)
  float currentAngle = atan2(-a.acceleration.x, 
                             sqrt(a.acceleration.y * a.acceleration.y + 
                                  a.acceleration.z * a.acceleration.z)) * 180.0 / M_PI;

  // --- PID Calculation ---
  error = setpoint - currentAngle;
  
  // Accumulate integral (with windup protection limit)
  integral += error * dt;
  integral = constrain(integral, -20.0, 20.0);

  // Derivative: rate of change of error
  derivative = (error - lastError) / dt;
  lastError = error;

  // Compute total PID output
  output = (Kp * error) + (Ki * integral) + (Kd * derivative);

  // Map PID output to Servo angle (Center is 90 degrees)
  int servoAngle = constrain(90 + (int)output, 0, 180);
  stabilizationServo.write(servoAngle);

  // Debug output
  Serial.print("Angle: ");
  Serial.print(currentAngle);
  Serial.print(" | Servo output: ");
  Serial.println(servoAngle);

  delay(10); // Loop runs at roughly 100 Hz
}
