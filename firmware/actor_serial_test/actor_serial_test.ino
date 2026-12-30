#include "balancebot_actor.h"

const float examples[4][5] = {
  {0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
  {0.1f, 0.0f, 0.0f, 0.0f, 0.0f},
  {-0.1f, 0.0f, 0.0f, 0.0f, 0.0f},
  {0.05f, 0.1f, 0.01f, 0.02f, 0.3f}
};
const float expected[4] = {
  -0.14610046f, 0.53886187f, -0.74215853f, 0.52731973f
};
void setup() {
  Serial.begin(115200);
  delay(1200);
  Serial.println("Actor test (NO MOTOR OUTPUT)");
  for (int i = 0; i < 4; ++i) {
    float got = BalanceActor::predict(examples[i]);
    float err = fabsf(got - expected[i]);
    Serial.printf("case %d: actual=%.7f expected=%.7f err=%.7f %s\n",
                  i, got, expected[i], err, err < 0.0005f ? "PASS" : "FAIL");
  }
}
void loop() {}
