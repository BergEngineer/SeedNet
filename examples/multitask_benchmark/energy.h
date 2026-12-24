/* Optional instrument-triggered energy mode; choose a verified free GPIO.
 * Profile index refers to generated metadata.json order. No current is
 * estimated by the MCU; an external instrument measures voltage and current.
 */
#pragma once
#include <Arduino.h>
#include <esp_timer.h>
#include "benchmark_data.h"
#ifndef SEEDNET_ENERGY_CALLS
#define SEEDNET_ENERGY_CALLS 4096
#endif
static_assert(SEEDNET_ENERGY_CALLS>0,"positive inference count");
static_assert(SEEDNET_ENERGY_PROFILE>=0 && SEEDNET_ENERGY_PROFILE<BENCH_MODELS,"valid profile index");
static volatile uint32_t energy_sink=0;
static void energy_window(const BenchModel& m,bool active,unsigned round){
    int32_t out[MAX_OUTPUTS]={0};
    for(unsigned i=0;i<16;i++)m.fn(m.input+(i%m.samples)*m.stride,out);
    Serial.printf("WINDOW,%s,%s,%u,%u\n",m.name,active?"inference":"active_loop_reference",round,SEEDNET_ENERGY_CALLS);
    Serial.flush();delay(300);
    digitalWrite(SEEDNET_ENERGY_GPIO,HIGH);
    int64_t start=esp_timer_get_time();
    for(unsigned i=0;i<SEEDNET_ENERGY_CALLS;i++){
        const int8_t* input=m.input+(i%m.samples)*m.stride;
        if(active)m.fn(input,out);
        else energy_sink+=(uint32_t)input[0];
        energy_sink+=(uint32_t)out[i%m.outputs];
    }
    int64_t elapsed=esp_timer_get_time()-start;
    digitalWrite(SEEDNET_ENERGY_GPIO,LOW);
    Serial.printf("END,%s,%u,%lld,%lu\n",active?"inference":"active_loop_reference",round,(long long)elapsed,(unsigned long)energy_sink);
    Serial.flush();delay(700);
}
void setup(){
    pinMode(SEEDNET_ENERGY_GPIO,OUTPUT);digitalWrite(SEEDNET_ENERGY_GPIO,LOW);
    Serial.begin(115200);delay(2000);
    Serial.printf("ENERGY_META,%s,%u,%s,%u\n",ESP.getChipModel(),ESP.getCpuFreqMHz(),bench_models[SEEDNET_ENERGY_PROFILE].name,SEEDNET_ENERGY_CALLS);
}
void loop(){
    const BenchModel& m=bench_models[SEEDNET_ENERGY_PROFILE];
    // Alternate order between repeats to reduce time/order bias.
    for(unsigned r=0;r<6;r++){energy_window(m,r%2==0,r);energy_window(m,r%2!=0,r);}
    Serial.println("ENERGY_END");delay(5000);
}
