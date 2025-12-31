#ifndef DEFINES_H_
#define DEFINES_H_

#include "ap_fixed.h"
#include "ap_int.h"
#include "nnet_utils/nnet_types.h"
#include <array>
#include <cstddef>
#include <cstdio>
#include <tuple>
#include <tuple>


// hls-fpga-machine-learning insert numbers

// hls-fpga-machine-learning insert layer-precision
typedef ap_fixed<32,16> input_t;
typedef ap_fixed<32,16> conv2d_accum_t;
typedef ap_fixed<32,16> layer2_t;
typedef ap_fixed<32,16> conv2d_weight_t;
typedef ap_fixed<32,16> conv2d_bias_t;
typedef ap_fixed<32,16> layer3_t;
typedef ap_fixed<18,8> conv2d_relu_table_t;
typedef ap_fixed<32,16> model_default_t;
typedef ap_fixed<32,16> layer4_t;
typedef ap_fixed<32,16> conv2d_1_accum_t;
typedef ap_fixed<32,16> layer5_t;
typedef ap_fixed<32,16> conv2d_1_weight_t;
typedef ap_fixed<32,16> conv2d_1_bias_t;
typedef ap_fixed<32,16> layer6_t;
typedef ap_fixed<18,8> conv2d_1_relu_table_t;
typedef ap_fixed<32,16> layer7_t;
typedef ap_fixed<32,16> conv2d_2_accum_t;
typedef ap_fixed<32,16> layer8_t;
typedef ap_fixed<32,16> conv2d_2_weight_t;
typedef ap_fixed<32,16> conv2d_2_bias_t;
typedef ap_fixed<32,16> layer9_t;
typedef ap_fixed<18,8> conv2d_2_relu_table_t;
typedef ap_fixed<32,16> global_average_pooling2d_accum_t;
typedef ap_fixed<32,16> layer10_t;
typedef ap_fixed<32,16> dense_accum_t;
typedef ap_fixed<32,16> layer11_t;
typedef ap_fixed<32,16> dense_weight_t;
typedef ap_fixed<32,16> dense_bias_t;
typedef ap_uint<1> layer11_index;
typedef ap_fixed<32,16> layer12_t;
typedef ap_fixed<18,8> dense_relu_table_t;
typedef ap_fixed<32,16> output_logits_accum_t;
typedef ap_fixed<32,16> result_t;
typedef ap_fixed<32,16> output_logits_weight_t;
typedef ap_fixed<32,16> output_logits_bias_t;
typedef ap_uint<1> layer14_index;

// hls-fpga-machine-learning insert emulator-defines


#endif
