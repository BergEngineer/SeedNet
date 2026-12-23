/* All model kernels operate on identical fixed holdout windows. No actuators. */
#include <Arduino.h>
#include <esp_timer.h>
#include "benchmark_data.h"

static constexpr unsigned ROUNDS=7, REPEAT=24;
static volatile uint32_t checksum=0;

struct Result { unsigned accuracy,exact; uint32_t median_ns,min_ns,max_ns; unsigned base_stack,post_stack; };
struct Job {const BenchModel* m; Result r; TaskHandle_t waiter;};

static void run_benchmark(void* arg) {
  Job* job=(Job*)arg;const BenchModel& m=*job->m;int32_t out[BENCH_OUTPUTS];uint32_t timings[ROUNDS];
  unsigned good=0,exact=0;
  // Initial stack high-water (ESP-IDF reports bytes, not a pure kernel frame).
  job->r.base_stack=uxTaskGetStackHighWaterMark(nullptr);
  for(unsigned i=0;i<BENCH_SAMPLES;i++){
    m.fn(bench_samples[i],out);
    unsigned best=0;bool same=true;
    for(unsigned j=0;j<BENCH_OUTPUTS;j++){ if(out[j]>out[best])best=j; if(out[j]!=m.ref[i][j])same=false; }
    good+=(best==bench_labels[i]);exact+=same;
  }
  for(unsigned i=0;i<16;i++)m.fn(bench_samples[i],out);
  for(unsigned r=0;r<ROUNDS;r++){
    int64_t start=esp_timer_get_time();
    for(unsigned repeat=0;repeat<REPEAT;repeat++)for(unsigned i=0;i<BENCH_SAMPLES;i++){
      __asm__ __volatile__("" ::: "memory");
      m.fn(bench_samples[(i+r)%BENCH_SAMPLES],out);
      checksum+=(uint32_t)out[(i+repeat)%BENCH_OUTPUTS];
    }
    int64_t us=esp_timer_get_time()-start;
    timings[r]=(uint32_t)((us*1000)/(REPEAT*BENCH_SAMPLES));
    delay(1); // let scheduler run between batches, outside timing
  }
  for(unsigned i=1;i<ROUNDS;i++){uint32_t v=timings[i];unsigned j=i;while(j&&timings[j-1]>v){timings[j]=timings[j-1];j--;}timings[j]=v;}
  job->r.post_stack=uxTaskGetStackHighWaterMark(nullptr);
  job->r.accuracy=good;job->r.exact=exact;job->r.median_ns=timings[ROUNDS/2];job->r.min_ns=timings[0];job->r.max_ns=timings[ROUNDS-1];
  xTaskNotifyGive(job->waiter);vTaskDelete(nullptr);
}
void setup(){
  Serial.begin(115200);delay(2000);
}
void loop(){
  // Wait for START from the host or repeat every 20 s if monitor is opened after boot.
  static bool ran=false; static unsigned long last=0;
  bool start=false;
  while(Serial.available()){if(Serial.read()=='S')start=true;}
  if(ran&&!start&&millis()-last<20000){delay(20);return;}
  ran=true;
  Serial.println("SEEDNET_BEGIN");
  Serial.printf("META,chip,%s,cpu_mhz,%u,cores,%u,flash_bytes,%u,combined_sketch_bytes,%u,sdk,%s\n",ESP.getChipModel(),ESP.getCpuFreqMHz(),ESP.getChipCores(),ESP.getFlashChipSize(),ESP.getSketchSize(),ESP.getSdkVersion());
  Serial.println("model,param_bytes,activation_bytes,tile_array_bytes,route_scalar_bytes,correct,exact,samples,median_ns,min_ns,max_ns,task_stack_before_free,task_stack_after_free");
  for(unsigned i=0;i<BENCH_MODELS;i++){
    Job j{};j.m=&bench_models[i];j.waiter=xTaskGetCurrentTaskHandle();
    BaseType_t status=xTaskCreatePinnedToCore(run_benchmark,"seednetbench",8192,&j,1,nullptr,xPortGetCoreID());
    if(status!=pdPASS){Serial.println("ERROR,task_create");break;}
    ulTaskNotifyTake(pdTRUE,portMAX_DELAY);
    const BenchModel& m=*j.m;Result r=j.r;
    Serial.printf("%s,%u,%u,%u,%u,%u,%u,%u,%lu,%lu,%lu,%u,%u\n",m.name,m.params,m.activation,m.table,m.route,r.accuracy,r.exact,BENCH_SAMPLES,(unsigned long)r.median_ns,(unsigned long)r.min_ns,(unsigned long)r.max_ns,r.base_stack,r.post_stack);
    delay(100);
  }
  Serial.printf("SEEDNET_END,%lu\n",(unsigned long)checksum);Serial.flush();last=millis();
}
