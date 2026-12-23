#include "dense17q4_model.h"
extern "C" __attribute__((noinline)) void dense17q4_predict(const int8_t*x,int32_t*y){seednet_predict_int8(x,y);}
