#include "brain.h"
#include "samples.h"

void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.print("Model data bytes (not linked flash): "); Serial.println(SEEDNET_MODEL_DATA_BYTES);
  Serial.print("Hidden activation bytes: "); Serial.println(SEEDNET_ACTIVATION_BYTES);
  Serial.print("Additional tile cache scratch bytes: "); Serial.println(SEEDNET_TILE_SCRATCH_BYTES);
  unsigned correct=0, parity=0;
  for (unsigned i=0;i<SAMPLE_COUNT;i++) {
    int32_t logits[SEEDNET_OUTPUTS];
    // Repeat the inference to get timing on platforms with coarse timers.
    unsigned long start=micros();
    for (unsigned repeat=0;repeat<50;repeat++) {
      __asm__ __volatile__("" ::: "memory");
      seednet_predict_int8(samples[i],logits);
      // Volatile read prevents optimizing the repeated work away.
      volatile int32_t sink=logits[repeat%SEEDNET_OUTPUTS]; (void)sink;
    }
    float elapsed=(micros()-start)/50.0f;
    unsigned best=0;
    for(unsigned j=1;j<SEEDNET_OUTPUTS;j++) if(logits[j]>logits[best]) best=j;
    correct+=best==expected[i]; parity+=best==reference[i];
    Serial.print("Sample ");Serial.print(i);Serial.print(" predicted ");Serial.print(best);
    Serial.print(" expected ");Serial.print(expected[i]);Serial.print(" time us ");Serial.println(elapsed);
  }
  Serial.print("Correct / 10: ");Serial.println(correct);
  Serial.print("Matching host / 10: ");Serial.println(parity);
}
void loop() {}
