#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include "ppo_actor.h"

// ESP32-S3 hardware. No motors are driven by this diagnostic firmware.
constexpr uint8_t SDA_PIN = 8;
constexpr uint8_t SCL_PIN = 9;
constexpr uint8_t MPU_ADDR = 0x68;
constexpr uint8_t MOTOR_PINS[] = {10, 11, 6, 7};
constexpr uint8_t LEFT_A = 12, LEFT_B = 13;
constexpr uint8_t RIGHT_A = 17, RIGHT_B = 18;
constexpr float WHEEL_RADIUS = 0.0325f;
constexpr float COUNTS_PER_REV_X2 = 735.0f; // provisional; confirm by one-wheel revolution
constexpr float LEFT_SIGN = 1.0f;
constexpr float RIGHT_SIGN = -1.0f; // physical forward direction is negative raw right counts
constexpr float PI_F = 3.14159265358979323846f;
constexpr float DEG_TO_RAD_F = PI_F / 180.0f;
constexpr float RAD_TO_DEG_F = 180.0f / PI_F;
constexpr uint32_t PERIOD_US = 10000; // 100 Hz
constexpr float FILTER_ALPHA = 0.35f;
constexpr int CALIBRATION_SAMPLES = 400;

volatile int32_t leftCount = 0, rightCount = 0;
portMUX_TYPE encoderMux = portMUX_INITIALIZER_UNLOCKED;
bool ready = false;
float pitchRad = 0.0f, pitchAtStartRad = 0.0f;
float gyroYBiasDps = 0.0f;
float positionM = 0.0f, lastPositionM = 0.0f, velocityMps = 0.0f;
float previousAction = 0.0f;
uint32_t nextTickUs = 0, ticks = 0;

void IRAM_ATTR onLeftA() {
  const bool a = digitalRead(LEFT_A), b = digitalRead(LEFT_B);
  portENTER_CRITICAL_ISR(&encoderMux);
  leftCount += (a == b) ? 1 : -1;
  portEXIT_CRITICAL_ISR(&encoderMux);
}
void IRAM_ATTR onRightA() {
  const bool a = digitalRead(RIGHT_A), b = digitalRead(RIGHT_B);
  portENTER_CRITICAL_ISR(&encoderMux);
  rightCount += (a == b) ? 1 : -1;
  portEXIT_CRITICAL_ISR(&encoderMux);
}

float ppoPredict(const float obs[5]) {
  float h1[32], h2[32];
  for (int i = 0; i < 32; ++i) {
    float sum = ACTOR_B1[i];
    for (int j = 0; j < 5; ++j) sum += W1[i][j] * obs[j];
    h1[i] = tanhf(sum);
  }
  for (int i = 0; i < 32; ++i) {
    float sum = B2[i];
    for (int j = 0; j < 32; ++j) sum += W2[i][j] * h1[j];
    h2[i] = tanhf(sum);
  }
  float action = B3[0];
  for (int j = 0; j < 32; ++j) action += W3[0][j] * h2[j];
  return constrain(action, -1.0f, 1.0f);
}

bool mpuWrite(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

bool mpuRead(float &ax, float &az, float &gyroYdps) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)14) != 14) return false;
  int16_t v[7];
  for (int i = 0; i < 7; ++i) {
    const uint16_t hi = (uint8_t)Wire.read();
    const uint16_t lo = (uint8_t)Wire.read();
    v[i] = (int16_t)((hi << 8) | lo);
  }
  ax = v[0] / 16384.0f; // MPU6050 accel: +/-2g
  az = v[2] / 16384.0f;
  gyroYdps = v[5] / 131.0f; // gyro: +/-250 deg/s
  return true;
}

bool calibrateGyro() {
  // Reject unstable startup calibration, instead of silently accepting a bad bias.
  float ax, az, gy;
  double sum = 0.0, sumSq = 0.0;
  for (int i = 0; i < CALIBRATION_SAMPLES; ++i) {
    if (!mpuRead(ax, az, gy)) return false;
    sum += gy;
    sumSq += (double)gy * gy;
    delay(5);
  }
  const double mean = sum / CALIBRATION_SAMPLES;
  const double variance = fmax(0.0, sumSq / CALIBRATION_SAMPLES - mean * mean);
  const float sigma = (float)sqrt(variance);
  Serial.print("gyro_bias_dps="); Serial.println(mean, 5);
  Serial.print("gyro_noise_std_dps="); Serial.println(sigma, 5);
  if (sigma > 1.5f) {
    Serial.println("CALIBRATION UNSTABLE: hold chassis motionless, press RESET. MOTORS OFF");
    return false;
  }
  gyroYBiasDps = (float)mean;
  return true;
}

void setup() {
  for (const uint8_t pin : MOTOR_PINS) {
    pinMode(pin, OUTPUT);
    digitalWrite(pin, LOW);
  }
  Serial.begin(115200);
  delay(1000);

  pinMode(LEFT_A, INPUT_PULLUP);
  pinMode(LEFT_B, INPUT_PULLUP);
  pinMode(RIGHT_A, INPUT_PULLUP);
  pinMode(RIGHT_B, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(LEFT_A), onLeftA, CHANGE);
  attachInterrupt(digitalPinToInterrupt(RIGHT_A), onRightA, CHANGE);

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);
  Wire.setTimeOut(20);
  if (!mpuWrite(0x6B, 0x00) || !mpuWrite(0x1B, 0x00) || !mpuWrite(0x1C, 0x00)) {
    Serial.println("MPU INIT FAILED; MOTORS OFF");
    return;
  }
  Serial.println("Hold chassis absolutely motionless for 2 seconds...");
  if (!calibrateGyro()) {
    Serial.println("MPU CALIBRATION FAILED; MOTORS OFF");
    return;
  }
  float ax, az, gy;
  if (!mpuRead(ax, az, gy)) {
    Serial.println("INITIAL IMU READ FAILED; MOTORS OFF");
    return;
  }
  pitchRad = atan2f(-ax, az);
  pitchAtStartRad = pitchRad; // diagnostic zero only; NOT calibrated upright reference
  portENTER_CRITICAL(&encoderMux);
  leftCount = 0;
  rightCount = 0;
  portEXIT_CRITICAL(&encoderMux);
  lastPositionM = 0.0f;
  positionM = 0.0f;
  velocityMps = 0.0f;
  previousAction = 0.0f;
  nextTickUs = micros() + PERIOD_US;
  ready = true;
  Serial.println("IMU + ENCODERS + PPO READY | MOTORS ALWAYS OFF");
  Serial.println("ms,pitch_deg,rate_deg_s,left_raw,right_raw,position_m,velocity_mps,action,gyro_bias_dps");
}

void loop() {
  if (!ready) return;
  const uint32_t now = micros();
  if ((int32_t)(now - nextTickUs) < 0) return;
  nextTickUs += PERIOD_US;
  if ((int32_t)(now - nextTickUs) >= 0) nextTickUs = now + PERIOD_US;

  float ax, az, gy;
  if (!mpuRead(ax, az, gy)) {
    ready = false;
    Serial.println("IMU READ FAILED; MOTORS OFF");
    return;
  }
  const float rateRadS = (gy - gyroYBiasDps) * DEG_TO_RAD_F;
  const float accelPitch = atan2f(-ax, az);
  const float pred = pitchRad + rateRadS * 0.01f;
  const float correction = atan2f(sinf(accelPitch - pred), cosf(accelPitch - pred));
  pitchRad = pred + 0.005f * correction;
  const float relativePitchRad = pitchRad - pitchAtStartRad;

  int32_t lc, rc;
  portENTER_CRITICAL(&encoderMux);
  lc = leftCount;
  rc = rightCount;
  portEXIT_CRITICAL(&encoderMux);
  const float leftAngleRad = LEFT_SIGN * lc * 2.0f * PI_F / COUNTS_PER_REV_X2;
  const float rightAngleRad = RIGHT_SIGN * rc * 2.0f * PI_F / COUNTS_PER_REV_X2;
  const float averageAngleRad = 0.5f * (leftAngleRad + rightAngleRad);
  // Tentative odometry: keep pitch compensation as the earlier Python model did.
  // This is diagnostic until sim observation conventions are verified.
  positionM = WHEEL_RADIUS * (averageAngleRad + relativePitchRad);
  const float rawVelocity = (positionM - lastPositionM) / 0.01f;
  velocityMps = FILTER_ALPHA * rawVelocity + (1.0f - FILTER_ALPHA) * velocityMps;
  lastPositionM = positionM;

  const float obs[5] = {relativePitchRad, rateRadS, positionM, velocityMps, previousAction};
  const float action = ppoPredict(obs);
  previousAction = action;

  if (++ticks % 10 == 0) {
    Serial.print(millis()); Serial.print(',');
    Serial.print(relativePitchRad * RAD_TO_DEG_F, 3); Serial.print(',');
    Serial.print(rateRadS * RAD_TO_DEG_F, 3); Serial.print(',');
    Serial.print(lc); Serial.print(',');
    Serial.print(rc); Serial.print(',');
    Serial.print(positionM, 5); Serial.print(',');
    Serial.print(velocityMps, 5); Serial.print(',');
    Serial.print(action, 6); Serial.print(',');
    Serial.println(gyroYBiasDps, 5);
  }
  // No call to LEDC/PWM and no GPIO change: motor power must remain disconnected.
}
