//#include <iostream>

#include "myproject.h"
#include "parameters.h"


void myproject(
    input_t input_layer[16*16*1],
    result_t layer14_out[8]
) {

    // hls-fpga-machine-learning insert IO
    #pragma HLS ARRAY_RESHAPE variable=input_layer complete dim=0
    #pragma HLS ARRAY_PARTITION variable=layer14_out complete dim=0
    #pragma HLS INTERFACE ap_vld port=input_layer,layer14_out 
    //#pragma HLS DATAFLOW

    // hls-fpga-machine-learning insert load weights
#ifndef __SYNTHESIS__
    static bool loaded_weights = false;
    if (!loaded_weights) {
        nnet::load_weights_from_txt<conv2d_weight_t, 144>(w2, "w2.txt");
        nnet::load_weights_from_txt<conv2d_bias_t, 16>(b2, "b2.txt");
        nnet::load_weights_from_txt<conv2d_1_weight_t, 4608>(w5, "w5.txt");
        nnet::load_weights_from_txt<conv2d_1_bias_t, 32>(b5, "b5.txt");
        nnet::load_weights_from_txt<conv2d_2_weight_t, 8192>(w8, "w8.txt");
        nnet::load_weights_from_txt<conv2d_2_bias_t, 64>(b8, "b8.txt");
        nnet::load_weights_from_txt<dense_weight_t, 2048>(w11, "w11.txt");
        nnet::load_weights_from_txt<dense_bias_t, 32>(b11, "b11.txt");
        nnet::load_weights_from_txt<output_logits_weight_t, 256>(w14, "w14.txt");
        nnet::load_weights_from_txt<output_logits_bias_t, 8>(b14, "b14.txt");
        loaded_weights = true;    }
#endif
    // ****************************************
    // NETWORK INSTANTIATION
    // ****************************************

    // hls-fpga-machine-learning insert layers

    layer2_t layer2_out[16*16*16];
        #pragma HLS ARRAY_PARTITION variable=layer2_out cyclic factor=16 dim=1

        layer3_t layer3_out[16*16*16];
        #pragma HLS ARRAY_PARTITION variable=layer3_out cyclic factor=16 dim=1

        layer4_t layer4_out[8*8*16];
        #pragma HLS ARRAY_PARTITION variable=layer4_out cyclic factor=8 dim=1

        layer5_t layer5_out[8*8*32];
        #pragma HLS ARRAY_PARTITION variable=layer5_out cyclic factor=16 dim=1

        layer6_t layer6_out[8*8*32];
        #pragma HLS ARRAY_PARTITION variable=layer6_out cyclic factor=16 dim=1

        layer7_t layer7_out[4*4*32];
        #pragma HLS ARRAY_PARTITION variable=layer7_out cyclic factor=8 dim=1

        layer8_t layer8_out[4*4*64];
        #pragma HLS ARRAY_PARTITION variable=layer8_out cyclic factor=8 dim=1

        layer9_t layer9_out[4*4*64];
        #pragma HLS ARRAY_PARTITION variable=layer9_out cyclic factor=8 dim=1

        layer10_t layer10_out[64];
        #pragma HLS ARRAY_PARTITION variable=layer10_out complete dim=0

        layer11_t layer11_out[32];
        #pragma HLS ARRAY_PARTITION variable=layer11_out complete dim=0

        layer12_t layer12_out[32];
        #pragma HLS ARRAY_PARTITION variable=layer12_out complete dim=0

    nnet::conv_2d_cl<input_t, layer2_t, config2>(input_layer, layer2_out, w2, b2); // conv2d

    nnet::relu<layer2_t, layer3_t, relu_config3>(layer2_out, layer3_out); // conv2d_relu

    nnet::pooling2d_cl<layer3_t, layer4_t, config4>(layer3_out, layer4_out); // max_pooling2d

    nnet::conv_2d_cl<layer4_t, layer5_t, config5>(layer4_out, layer5_out, w5, b5); // conv2d_1

    nnet::relu<layer5_t, layer6_t, relu_config6>(layer5_out, layer6_out); // conv2d_1_relu

    nnet::pooling2d_cl<layer6_t, layer7_t, config7>(layer6_out, layer7_out); // max_pooling2d_1

    nnet::conv_2d_cl<layer7_t, layer8_t, config8>(layer7_out, layer8_out, w8, b8); // conv2d_2

    nnet::relu<layer8_t, layer9_t, relu_config9>(layer8_out, layer9_out); // conv2d_2_relu

    nnet::global_pooling2d_cl<layer9_t, layer10_t, config10>(layer9_out, layer10_out); // global_average_pooling2d

    nnet::dense<layer10_t, layer11_t, config11>(layer10_out, layer11_out, w11, b11); // dense

    nnet::relu<layer11_t, layer12_t, relu_config12>(layer11_out, layer12_out); // dense_relu

    nnet::dense<layer12_t, result_t, config14>(layer12_out, layer14_out, w14, b14); // output_logits

}

