#include <Arduino.h>
#include <math.h>
#include "balancebot_actor.h"

float predict(const float obs[5]) {
  float h1[32];
  float h2[32];

  for (int i = 0; i < 32; ++i) {
    float sum = BIAS1[i];
    for (int j = 0; j < 5; ++j) {
      sum += W1[i][j] * obs[j];
    }
    h1[i] = tanhf(sum);
  }

  for (int i = 0; i < 32; ++i) {
    float sum = B2[i];
    for (int j = 0; j < 32; ++j) {
      sum += W2[i][j] * h1[j];
    }
    h2[i] = tanhf(sum);
  }

  float action = B3[0];
  for (int j = 0; j < 32; ++j) {
    action += W3[0][j] * h2[j];
  }
  return constrain(action, -1.0f, 1.0f);
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("ESP32-S3 MLP Test");

  const float obs[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float action = predict(obs);
  Serial.print("MLP Action: ");
  Serial.println(action, 6);
}

void loop() {}
