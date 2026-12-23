/* Portable host demo, also documents the integer kernel API. */
#include <stdio.h>
#include "arduino_integer/brain.h"
#include "arduino_integer/samples.h"
int main(void) {
  unsigned correct=0, parity=0;
  for(unsigned i=0;i<SAMPLE_COUNT;i++) {
    int32_t out[SEEDNET_OUTPUTS];seednet_predict_int8(samples[i],out);
    unsigned best=0;
    for(unsigned j=1;j<SEEDNET_OUTPUTS;j++)if(out[j]>out[best])best=j;
    correct+=best==expected[i]; parity+=best==reference[i];
    printf("sample %u predicted %u expected %u\n",i,best,expected[i]);
  }
  printf("Correct: %u/%d; host parity: %u/%d; parameter bytes: %d; activation bytes: %d\n",correct,SAMPLE_COUNT,parity,SAMPLE_COUNT,SEEDNET_MODEL_DATA_BYTES,SEEDNET_ACTIVATION_BYTES);
  return parity==SAMPLE_COUNT?0:1;
}
