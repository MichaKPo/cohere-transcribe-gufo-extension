// One tile emits 32 consecutive rows. For SwiGLU the weights are ordered
// as 32 gate rows followed by the corresponding 32 up rows.
#include <aie_api/aie.hpp>
#include <stdint.h>

namespace {
enum Phase { Normalize, Residual, GateUp, Down };
using V = aie::vector<float, 16>;
alignas(64) float aux[1024], scales[48], rows[64], normalized[1024];
alignas(64) int8_t codes[3072];
int kind, core, chunk, record, position, row;
float sum;

V scalar(float x) { return aie::broadcast<float, 16>(x); }
V product(V x, V y) { return aie::mul(x, y).to_vector<float>(); }

void rms_norm(const float* x) {
  auto squares = aie::zeros<accfloat, 16>();
  for (int i = 0; i < 1024; i += 16) {
    V v = aie::load_v<16>(x + i);
    squares = aie::mac(squares, v, v);
  }
  V mean = product(scalar(aie::reduce_add(squares.to_vector<float>())), scalar(1.f / 1024));
  V factor = aie::invsqrt(aie::add(mean, scalar(2.44140625e-10f)));
  for (int i = 0; i < 1024; i += 16) {
    V v = product(aie::load_v<16>(x + i), factor);
    aie::store_v(normalized + i, product(v, aie::load_v<16>(aux + i)));
  }
}
}  // namespace

extern "C" void begin_phase(const float* extra, const int32_t* params, int id) {
  kind = params[0];
  core = id;
  chunk = record = position = row = 0;
  sum = 0;
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  for (int i = 0; i < 1024; i += 16)
    aie::store_v(aux + i, aie::load_v<16>(extra + i));
}

extern "C" void prepare(const float* x) {
  if (kind == Normalize || kind == GateUp) {
    rms_norm(x);
    x = normalized;
  }
  alignas(64) float maxima[16], inverse[16];
  for (int b = 0; b < 16; ++b) {
    V peak = scalar(0);
    for (int i = 0; i < 64; i += 16)
      peak = aie::max(peak, aie::abs(aie::load_v<16>(x + 64 * b + i)));
    maxima[b] = aie::reduce_max(peak);
  }
  V scale = product(aie::load_v<16>(maxima), scalar(1.f / 127));
  aie::store_v(scales + 16 * chunk, scale);
  auto zero = aie::le(scale, scalar(0));
  aie::store_v(inverse, aie::inv(aie::select(scale, scalar(1), zero)));
  for (int b = 0; b < 16; ++b) {
    V factor = scalar(inverse[b]);
    for (int i = 0; i < 64; i += 16) {
      int at = 64 * b + i;
      V v = product(aie::load_v<16>(x + at), factor);
      aie::store_v(codes + 1024 * chunk + at, aie::to_fixed<int8>(v, 0));
    }
  }
  ++chunk;
}

extern "C" void project(const int8_t* weights) {
  if ((record++ & 1) != (core & 1)) return;
  const auto* ws = reinterpret_cast<const float*>(weights + 4096);
  for (int g = 0; g < 4; ++g) {
    alignas(64) int32_t dots[16];
    for (int b = 0; b < 16; ++b) {
      auto x = aie::load_v<64>(codes + position * 1024 + b * 64);
      auto w = aie::load_v<64>(weights + g * 1024 + b * 64);
      dots[b] = aie::reduce_add(aie::mul(x, w).to_vector<int32>());
    }
    V factor = product(aie::load_v<16>(ws + 16 * g), aie::load_v<16>(scales + position * 16));
    sum += aie::reduce_add(product(aie::to_float(aie::load_v<16>(dots)), factor));
    if (++position == chunk) {
      rows[row++] = sum;
      position = 0;
      sum = 0;
    }
  }
}

extern "C" void finish_tile(float* out) {
  for (int i = 0; i < 32; i += 16) {
    V v = aie::load_v<16>(rows + i);
    if (kind == GateUp) {
      // Evaluate exp(-abs(x)) on a reduced interval in FP32. Repeated
      // squaring keeps the exponent nonpositive even for large gate values.
      V t = product(aie::min(aie::abs(v), scalar(32)), scalar(-1.f / 64));
      V e = scalar(1.f / 720);
      for (float coefficient : {1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f})
        e = aie::add(product(t, e), scalar(coefficient));
      for (int j = 0; j < 6; ++j) e = product(e, e);
      V reciprocal = aie::inv(aie::add(scalar(1), e));
      V sigmoid = aie::select(reciprocal, product(e, reciprocal), aie::lt(v, scalar(0)));
      v = product(product(v, sigmoid), aie::load_v<16>(rows + 32 + i));
    } else if (kind == Residual || kind == Down) {
      v = aie::add(v, aie::load_v<16>(aux + core * 32 + i));
    }
    aie::store_v(out + i, v);
  }
  row = 0;
}
