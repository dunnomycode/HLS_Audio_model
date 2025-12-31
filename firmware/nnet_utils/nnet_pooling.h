#ifndef NNET_POOLING_H_
#define NNET_POOLING_H_

#include "nnet_helpers.h"

// FIX 1: Hide iostream from synthesis to prevent Windows crash
#ifndef __SYNTHESIS__
#include <iostream>
#endif

namespace nnet {

// -------------------------------------------------------------------------
// FIX 2: Restore Base Configuration Structs
// These are required so parameters.h knows what "pooling2d_config" is.
// -------------------------------------------------------------------------
struct pooling1d_config {
    static const unsigned n_in = 10;
    static const unsigned pool_width = 2;
    static const unsigned stride_width = 2;
    static const unsigned n_filt = 10;
    static const unsigned pad_left = 0;
    static const unsigned pad_right = 0;
    static const bool count_pad = false;
    static const unsigned reuse_factor = 1;
};

struct pooling2d_config {
    static const unsigned in_height = 10;
    static const unsigned in_width = 10;
    static const unsigned n_filt = 10;
    static const unsigned stride_height = 2;
    static const unsigned stride_width = 2;
    static const unsigned pool_height = 2;
    static const unsigned pool_width = 2;
    static const unsigned out_height = 5;
    static const unsigned out_width = 5;
    static const unsigned pad_top = 0;
    static const unsigned pad_bottom = 0;
    static const unsigned pad_left = 0;
    static const unsigned pad_right = 0;
    static const bool count_pad = false;
    static const unsigned reuse_factor = 1;
};

// -------------------------------------------------------------------------
// FIX 3: Simplify Helper Functions (Use pointers *x instead of references)
// This fixes the "no matching function for call to pool_op" error.
// -------------------------------------------------------------------------

// Return the maximum value from an array
template <typename T, int N, typename accum_t> accum_t max(T *x) {
    T y = x[0];
    for (int i = 1; i < N; i++) {
        y = x[i] > y ? x[i] : y;
    }
    return y;
}

// Return the mean value from an array
template <typename T, int N, typename accum_t> accum_t avg(T *x) {
    accum_t y = 0;
    for (int i = 0; i < N; i++) {
        y += x[i];
    }
    y /= N;
    return y;
}

// Enumeration for pooling operation
enum Pool_Op { Max, Average };

// Main switch function
template <typename T, int N, Pool_Op op, typename accum_t>
accum_t pool_op(T *x) {
    switch (op) {
    case Max:
        return max<T, N, accum_t>(x);
    case Average:
        return avg<T, N, accum_t>(x);
    }
    return 0;
}

// -------------------------------------------------------------------------
// Implementation Functions
// -------------------------------------------------------------------------

template <class data_T, class res_T, typename CONFIG_T>
void pooling1d_cl(data_T data[CONFIG_T::n_in * CONFIG_T::n_filt],
                  res_T res[CONFIG_T::n_out * CONFIG_T::n_filt]) {
    assert(CONFIG_T::pad_left == 0 && CONFIG_T::pad_right == 0);
    assert(CONFIG_T::pool_width == CONFIG_T::stride_width);

    // FIX 4: Pipeline disabled to prevent Windows memory crash
    // #pragma HLS PIPELINE II=CONFIG_T::reuse_factor

    // TODO: Add 1D pooling implementation
}

template <class data_T, class res_T, typename CONFIG_T>
void pooling2d_cl(data_T data[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt],
                  res_T res[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_filt]) {
    assert(CONFIG_T::pad_left == 0 && CONFIG_T::pad_right == 0);
    assert(CONFIG_T::pad_top == 0 && CONFIG_T::pad_bottom == 0);
    assert(CONFIG_T::pool_width == CONFIG_T::stride_width);
    assert(CONFIG_T::pool_height == CONFIG_T::stride_height);

    // FIX 4: Pipeline disabled to prevent Windows memory crash
    // #pragma HLS PIPELINE II=CONFIG_T::reuse_factor

    for (int ff = 0; ff < CONFIG_T::n_filt; ff++) {
        for (int ii = 0; ii < CONFIG_T::out_height; ii++) {
            for (int jj = 0; jj < CONFIG_T::out_width; jj++) {
                data_T pool[CONFIG_T::pool_height * CONFIG_T::pool_width];

                // Fill the pool window
                for (int kk = 0; kk < CONFIG_T::pool_height; kk++) {
                    for (int ll = 0; ll < CONFIG_T::pool_width; ll++) {
                        pool[kk * CONFIG_T::pool_width + ll] =
                            data[(ii * CONFIG_T::stride_height + kk) * CONFIG_T::in_width * CONFIG_T::n_filt +
                                 (jj * CONFIG_T::stride_width + ll) * CONFIG_T::n_filt + ff];
                    }
                }
                // Perform the op
                res[ii * CONFIG_T::out_width * CONFIG_T::n_filt + jj * CONFIG_T::n_filt + ff] =
                    pool_op<data_T, CONFIG_T::pool_height * CONFIG_T::pool_width, CONFIG_T::pool_op, typename CONFIG_T::accum_t>(
                        pool);
            }
        }
    }
}

template <class data_T, class res_T, typename CONFIG_T>
void pooling2d_cf(data_T data[CONFIG_T::n_filt * CONFIG_T::in_height * CONFIG_T::in_width],
                  res_T res[CONFIG_T::n_filt * CONFIG_T::out_height * CONFIG_T::out_width]) {
    assert(CONFIG_T::pad_left == 0 && CONFIG_T::pad_right == 0);
    assert(CONFIG_T::pad_top == 0 && CONFIG_T::pad_bottom == 0);
    assert(CONFIG_T::pool_width == CONFIG_T::stride_width);
    assert(CONFIG_T::pool_height == CONFIG_T::stride_height);

    // FIX 4: Pipeline disabled
    // #pragma HLS PIPELINE II=CONFIG_T::reuse_factor

    for (int ff = 0; ff < CONFIG_T::n_filt; ff++) {
        for (int ii = 0; ii < CONFIG_T::out_height; ii++) {
            for (int jj = 0; jj < CONFIG_T::out_width; jj++) {
                data_T pool[CONFIG_T::pool_height * CONFIG_T::pool_width];
                for (int kk = 0; kk < CONFIG_T::pool_height; kk++) {
                    for (int ll = 0; ll < CONFIG_T::pool_width; ll++) {
                        pool[kk * CONFIG_T::pool_width + ll] =
                            data[ff * CONFIG_T::in_height * CONFIG_T::in_width +
                                 (ii * CONFIG_T::stride_height + kk) * CONFIG_T::in_width +
                                 (jj * CONFIG_T::stride_width + ll)];
                    }
                }
                res[ff * CONFIG_T::out_height * CONFIG_T::out_width + ii * CONFIG_T::out_width + jj] =
                    pool_op<data_T, CONFIG_T::pool_height * CONFIG_T::pool_width, CONFIG_T::pool_op, typename CONFIG_T::accum_t>(
                        pool);
            }
        }
    }
}

template <class data_T, class res_T, typename CONFIG_T>
void avg_pooling1d_cl(data_T data[CONFIG_T::in_width * CONFIG_T::n_filt], res_T res[CONFIG_T::out_width * CONFIG_T::n_filt]) {
    // TODO: Add 1D avg pooling implementation
}

template <class data_T, class res_T, typename CONFIG_T>
void avg_pooling2d_cl(data_T data[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt],
                      res_T res[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_filt]) {
    assert(CONFIG_T::pad_left == 0 && CONFIG_T::pad_right == 0);
    assert(CONFIG_T::pad_top == 0 && CONFIG_T::pad_bottom == 0);

    // FIX 4: Pipeline disabled
    // #pragma HLS PIPELINE II=CONFIG_T::reuse_factor

    for (int ff = 0; ff < CONFIG_T::n_filt; ff++) {
        for (int ii = 0; ii < CONFIG_T::out_height; ii++) {
            for (int jj = 0; jj < CONFIG_T::out_width; jj++) {
                typename CONFIG_T::accum_t sum = 0;
                for (int kk = 0; kk < CONFIG_T::pool_height; kk++) {
                    for (int ll = 0; ll < CONFIG_T::pool_width; ll++) {
                        sum += data[(ii * CONFIG_T::stride_height + kk) * CONFIG_T::in_width * CONFIG_T::n_filt +
                                    (jj * CONFIG_T::stride_width + ll) * CONFIG_T::n_filt + ff];
                    }
                }
                res[ii * CONFIG_T::out_width * CONFIG_T::n_filt + jj * CONFIG_T::n_filt + ff] =
                    sum / (CONFIG_T::pool_height * CONFIG_T::pool_width);
            }
        }
    }
}

template <class data_T, class res_T, typename CONFIG_T>
void global_pooling1d_cl(data_T data[CONFIG_T::n_in * CONFIG_T::n_filt], res_T res[CONFIG_T::n_filt]) {
    assert(CONFIG_T::pad_left == 0 && CONFIG_T::pad_right == 0);
    assert(CONFIG_T::pool_width == CONFIG_T::stride_width);

    // FIX 4: Pipeline disabled
    // #pragma HLS PIPELINE II=CONFIG_T::reuse_factor

    for (int ff = 0; ff < CONFIG_T::n_filt; ff++) {
        data_T pool[CONFIG_T::n_in];
        for (int ii = 0; ii < CONFIG_T::n_in; ii++) {
            pool[ii] = data[ii * CONFIG_T::n_filt + ff];
        }
        res[ff] = pool_op<data_T, CONFIG_T::n_in, CONFIG_T::pool_op, typename CONFIG_T::accum_t>(pool);
    }
}

template <class data_T, class res_T, typename CONFIG_T>
void global_pooling2d_cl(data_T data[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt],
                         res_T res[CONFIG_T::n_filt]) {
    assert(CONFIG_T::pad_left == 0 && CONFIG_T::pad_right == 0);
    assert(CONFIG_T::pad_top == 0 && CONFIG_T::pad_bottom == 0);
    assert(CONFIG_T::pool_width == CONFIG_T::stride_width);
    assert(CONFIG_T::pool_height == CONFIG_T::stride_height);

    // FIX 4: Pipeline disabled
    // #pragma HLS PIPELINE II=CONFIG_T::reuse_factor

FiltLoop:
    for (int filt = 0; filt < CONFIG_T::n_filt; filt++) {
        data_T pool[CONFIG_T::in_height * CONFIG_T::in_width];

    PoolLoop:
        for (int i = 0; i < CONFIG_T::in_height * CONFIG_T::in_width; i++) {
            pool[i] = data[i * CONFIG_T::n_filt + filt];
        }
        res[filt] = pool_op<data_T, CONFIG_T::in_height * CONFIG_T::in_width, CONFIG_T::pool_op, typename CONFIG_T::accum_t>(
            pool);
    }
}

} // namespace nnet

#endif
