#include "fused_decoder.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "model.hpp"

namespace cohere_transcribe {
namespace {
namespace host = gufo::npu::host;
constexpr int kDim = 1024, kStride = 1088, kCores = 32;
// State offsets in 32-bit words. Each input DMA reads 64 padding words.
constexpr int kHidden = 0, kSelf = kStride, kCross = 2 * kStride,
              kMixed = 3 * kStride, kGated = 4 * kStride, kOutput = 8192,
              kNorm = 24576;
static_assert(kNorm + (3 * Decoder::kLayers + 1) * kStride <= 65536);
}  // namespace

FusedDecoder::FusedDecoder(gufo::npu::Device& device, Decoder& decoder)
    : verify_(std::getenv("GUFO_COHERE_VERIFY_INT8") != nullptr),
      profile_(std::getenv("GUFO_NPU_PROFILE") != nullptr) {
  const auto dir = gufo::npu::FindDesign("cohere_fused");
  program_ = gufo::npu::Program::Load(device, dir / "cohere_fused.xclbin");
#ifdef _WIN32
  const auto library = dir / "cohere_fused_dispatch.dll";
#else
  const auto library = dir / "cohere_fused_dispatch.so";
#endif
  dispatch_ = gufo::npu::DispatchLibrary::Open(library, 9);
  state_ = program_.Allocate(65536 * 4, 3);
  weights_ = program_.Allocate(136 << 20, 4);
  std::memset(state_.data(), 0, state_.size());
  int next = kNorm;
  const auto norm = [&](const std::vector<float>& values) {
    const int at = next;
    std::memcpy(state_.as<float>().data() + at, values.data(),
                kDim * sizeof(float));
    next += kStride;
    return at;
  };
  std::vector<Phase> pending;
  for (auto& layer : decoder.layers_) {
    pending.push_back(
        Upload(layer.qkv, Normalize, kHidden, norm(layer.self_norm), kOutput));
    if (self_.empty())
      first_ = Compile(std::move(pending));
    else
      cross_.push_back(Compile(std::move(pending)));
    self_.push_back(
        Compile({Upload(layer.self_output, Residual, kMixed, kHidden, kSelf),
                 Upload(layer.cross_query, Normalize, kSelf,
                        norm(layer.cross_norm), kOutput)}));
    pending = {
        Upload(layer.cross_output, Residual, kMixed, kSelf, kCross),
        Upload(layer.gate_up, GateUp, kCross, norm(layer.ff_norm), kGated),
        Upload(layer.down, Down, kGated, kCross, kHidden)};
  }
  // Prompt tokens skip vocabulary scoring until the final prompt position.
  cross_.push_back(Compile(pending));
  pending.push_back(Upload(decoder.head_, Normalize, kHidden,
                           norm(decoder.final_norm_), kOutput));
  final_ = Compile(std::move(pending));
  state_.ToDevice();
}

FusedDecoder::Phase FusedDecoder::Upload(Int8Matrix& matrix, Kind kind,
                                         int source, int aux, int target) {
  const int width = matrix.inputs();
  const int tiles = matrix.outputs() / (kind == GateUp ? 2 : 1) / kDim;
  const int chunks = width / kDim;
  const int per_tile = 16 * chunks * (kind == GateUp ? 2 : 1);
  const int per_stream = tiles * per_tile;
  const int bytes = 16 * per_stream * kStride * 4;
  if (tiles <= 0 || chunks != (kind == Down ? 3 : 1) ||
      std::size_t(bytes) != matrix.scales_.size() * 68 ||
      used_ + bytes > weights_.size())
    throw std::runtime_error("Invalid fused Cohere matrix");
  std::vector<std::int8_t> packed(bytes);
  for (int core = 0; core < kCores; ++core)
    for (int tile = 0; tile < tiles; ++tile) {
      // Drains join four cores in each column, one 32-row tile at a time.
      const int first = ((core / 4 * tiles + tile) * 4 + core % 4) * 32;
      for (int r = 0; r < per_tile / 2; ++r) {
        const int record =
            core / 2 * per_stream + tile * per_tile + 2 * r + core % 2;
        auto* dst = packed.data() + record * kStride * 4;
        for (int b = 0; b < 64; ++b) {
          const int index = r * 64 + b;
          const int blocks = width / 64;
          const int line = index / blocks;
          const int row =
              first + line % 32 + (line / 32) * (matrix.outputs() / 2);
          const int block = index % blocks;
          constexpr int group = Int8Matrix::kRows;
          const int src = (row / group * blocks + block) * group + row % group;
          std::memcpy(dst + b * 64, matrix.weights_.data() + src * 64, 64);
          std::memcpy(dst + 4096 + b * 4, &matrix.scales_[row * blocks + block],
                      4);
        }
      }
    }
  std::memcpy(weights_.data() + used_, packed.data(), bytes);
  weights_.ToDevice(used_, bytes);
  const std::int32_t args[] = {int(used_ / 4), source,   aux,
                               target,         kind,     chunks,
                               tiles,          per_tile, per_stream};
  used_ += bytes;
  const auto words = dispatch_.Generate(args);
  if (words.size() <= 4 || words[3] != words.size_bytes())
    throw std::runtime_error("Invalid fused Cohere instruction stream");
  if (!verify_) {
    std::vector<std::int8_t>().swap(matrix.weights_);
    std::vector<float>().swap(matrix.scales_);
    std::vector<float>().swap(matrix.offsets_);
  }
  return {kind, source, aux, target, &matrix, {words.begin(), words.end()}};
}

FusedDecoder::Chain FusedDecoder::Compile(std::vector<Phase> phases) {
  // Gufo transaction header: version, device, operation count, byte count.
  // Each phase ends with all eight drains complete before the next reads S.
  std::vector<std::uint32_t> txn{phases[0].words[0], phases[0].words[1], 0, 0};
  for (auto& phase : phases) {
    txn[2] += phase.words[2];
    txn.insert(txn.end(), phase.words.begin() + 4, phase.words.end());
    std::vector<std::uint32_t>().swap(phase.words);
  }
  txn[3] = std::uint32_t(txn.size() * 4);
  auto instructions = program_.AllocateInstructions(txn.size());
  instructions.Assign(txn);
  return {std::move(phases), std::move(instructions)};
}

void FusedDecoder::Run(const Chain& chain, const float* input, int offset,
                       float* output) {
  std::memcpy(state_.as<float>().data() + offset, input, kDim * 4);
  state_.ToDevice(offset * 4, kDim * 4);
  const auto start = std::chrono::steady_clock::now();
  program_.Start(chain.instructions, {&state_, &weights_}).Wait();
  if (profile_)
    std::fprintf(stderr, "cohere_fused: %zu phases %.1f us\n",
                 chain.phases.size(),
                 std::chrono::duration<double, std::micro>(
                     std::chrono::steady_clock::now() - start)
                     .count());
  if (verify_) {
    state_.FromDevice();
    for (const auto& phase : chain.phases)
      Check(phase);
  }
  if (output) {
    const auto bytes = chain.phases.back().matrix->outputs() * sizeof(float);
    state_.FromDevice(kOutput * 4, bytes);
    std::memcpy(output, state_.as<float>().data() + kOutput, bytes);
  }
}

void FusedDecoder::Begin(const float* embedding, float* qkv) {
  Run(first_, embedding, kHidden, qkv);
}

void FusedDecoder::AfterSelf(int layer, const float* mixed, float* query) {
  Run(self_.at(layer), mixed, kMixed, query);
}

void FusedDecoder::AfterCross(int layer, const float* mixed, float* qkv,
                              float* logits) {
  const bool last = layer == Decoder::kLayers - 1;
  Run(last && logits ? final_ : cross_.at(layer), mixed, kMixed,
      last ? logits : qkv);
}

void FusedDecoder::Check(const Phase& phase) {
  const auto& matrix = *phase.matrix;
  const float* state = state_.as<float>().data();
  const float* x = state + phase.source;
  const float* aux = state + phase.aux;
  float normed[kDim];
  if (phase.kind == Normalize || phase.kind == GateUp) {
    host::RmsNormRows(x, normed, 1, kDim, aux, 2.44140625e-10f);
    x = normed;
  }
  Int8Matrix::Vector quantized;
  Int8Matrix::Quantize(x, matrix.inputs(), &quantized);
  int n = matrix.outputs();
  std::vector<float> expected(n);
  matrix.Multiply(quantized, expected.data(), 0, n);
  if (phase.kind == GateUp) {
    n /= 2;
    std::vector<float> gated(n);
    host::GatedRows(expected.data(), 0, expected.data() + n, 0, gated.data(), 0,
                    1, n, host::Activation::kSilu);
    expected.swap(gated);
  }
  double err = 0, power = 0;
  for (int i = 0; i < n; ++i) {
    float value = expected[i];
    if (phase.kind == Residual || phase.kind == Down)
      value += aux[i];
    const double delta = value - state[phase.target + i];
    err += delta * delta;
    power += double(value) * value;
  }
  const double relative = std::sqrt(err / (power + 1e-20));
  std::fprintf(stderr, "cohere_check: phase %d relative %.7g\n",
               int(phase.kind), relative);
  if (!std::isfinite(relative) || relative > 0.02)
    throw std::runtime_error("Fused Cohere phase failed CPU reference check");
}

}  // namespace cohere_transcribe
