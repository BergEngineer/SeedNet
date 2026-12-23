/* Dry example, no motors or sensors. brain.h is trained on grayscale 8x8 digits.
   ESP32/Arduino boards with enough RAM and flash; no physical board validated. */
#include "brain.h"
float input[SEEDNET_INPUTS] = {0};
float output[SEEDNET_OUTPUTS];
void setup() {
  Serial.begin(115200);
  unsigned long start=micros();
  seednet_predict(input,output);
  unsigned long elapsed=micros()-start;
  int best=0;
  for (int i=1;i<SEEDNET_OUTPUTS;++i) if(output[i]>output[best]) best=i;
  Serial.print("Predicted class (zero input is out of distribution): ");
  Serial.println(best);
  Serial.print("Inference microseconds: "); Serial.println(elapsed);
}
void loop() {}
