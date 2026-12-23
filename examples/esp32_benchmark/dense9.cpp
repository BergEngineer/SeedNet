#include "dense9_model.h"
extern "C" __attribute__((noinline)) void dense9_predict(const int8_t*x,int32_t*y){seednet_predict_int8(x,y);}
