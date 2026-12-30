#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

#include "Core/Device.h"
#include "Core/LowPrecisionFloat.h"
#include "Core/TensorDispatch.h"
#include "Layers/GraphModule.h"
#include "Kernals/audio_ops.h"
#include "Kernals/flux2_ops.h"
#include "Kernals/inference_ops.h"
#include "Kernals/recurrent_ops.h"

namespace elman::nn {
namespace {
Shape integers(const Json& value) {
  Shape result;
  for (const Json& item : value.array()) {
    result.push_back(item.integer());
  }
  return result;
}

void register_executor(std::unordered_map<std::string, OperationExecutor>& map,
                       const char* name, OperationExecutor fn) {
  if (!map.emplace(name, fn).second) {
    throw std::logic_error(std::string("Duplicate graph kernal executor: ") + name);
  }
}
}  // namespace

const Json& kernal_catalog() {
  static const Json catalog = [] {
    // Separate literals avoid MSVC's per-literal and concatenated-string limits.
    const char* const chunks[] = {
#include "KernalCatalog.inc"
    };
    std::string text;
    for (const char* chunk : chunks) text += chunk;
    return language::parse_catalog(text);
  }();
  return catalog;
}

void validate_operation(const std::string& type, const Json& config,
                        size_t inputs, size_t outputs) {
  const auto& entries = kernal_catalog().at("entries");
  if (!entries.contains(type)) {
    throw std::invalid_argument("Unknown layer/kernal: " + type);
  }
  const auto& spec = entries.at(type);
  for (const auto& key : {"inputs", "outputs"}) {
    const auto& ports = spec.at(key).array();
    int minimum = 0;
    int maximum = static_cast<int>(ports.size());
    for (const auto& port : ports) {
      if (!port.contains("default") && !port.contains("default_expression")) {
        ++minimum;
      }
      if (port.bool_or("variadic", false)) {
        maximum = -1;
      }
    }
    minimum = spec.int_or(std::string("min_") + key, minimum);
    maximum = spec.int_or(std::string("max_") + key, maximum);
    const auto count = std::string(key) == "inputs" ? inputs : outputs;
    if (count < size_t(minimum) || (maximum >= 0 && count > size_t(maximum))) {
      throw std::invalid_argument("Invalid input/output arity: " + type);
    }
  }
  const Json empty(Json::Object{});
  const auto& fields = spec.contains("config") ? spec.at("config") : empty;
  for (const auto& item : config.object()) {
    if (!fields.contains(item.first)) {
      throw std::invalid_argument("Unknown config field: " + type + "." +
                                  item.first);
    }
  }
  for (const auto& field : fields.object()) {
    const auto& key = field.first;
    if (!config.contains(key)) {
      if (!field.second.contains("default") &&
          !field.second.contains("default_expression")) {
        throw std::invalid_argument("Missing config field: " + type + "." +
                                    key);
      }
      continue;
    }
    const auto& value = config.at(key);
    const auto kind = field.second.at("type").string();
    if (kind == "integer") {
      value.integer();
    } else if (kind == "number") {
      value.number();
    } else if (kind == "boolean") {
      value.boolean();
    } else if (kind == "array") {
      value.array();
    } else if (kind == "object") {
      value.object();
    } else {
      value.string();
    }
    if (field.second.contains("enum")) {
      bool found = false;
      for (const auto& allowed : field.second.at("enum").array()) {
        found |= allowed.string() == value.string();
      }
      if (!found) {
        throw std::invalid_argument("Invalid enum: " + type + "." + key);
      }
    }
  }
}

OperationExecutor resolve_operation(const std::string& type) {
  static const std::unordered_map<std::string, OperationExecutor> table = [] {
    std::unordered_map<std::string, OperationExecutor> map;
    register_executor(map, "zeros", [](const std::vector<Tensor>&, const Json& p, Backend backend, uint32_t, bool) -> std::vector<Tensor> {
      return {Tensor::zeros(integers(p.at("shape")), backend, false, parse_dtype(p.string_or("dtype", "float32")))};
    });
    register_executor(map, "ones", [](const std::vector<Tensor>&, const Json& p, Backend backend, uint32_t, bool) -> std::vector<Tensor> {
      return {Tensor::ones(integers(p.at("shape")), backend, false, parse_dtype(p.string_or("dtype", "float32")))};
    });
    register_executor(map, "normal", [](const std::vector<Tensor>&, const Json& p, Backend backend, uint32_t seed, bool) -> std::vector<Tensor> {
      return {Tensor::normal(integers(p.at("shape")), p.number_or("mean", 0), p.number_or("stddev", 1), seed, backend, false, parse_dtype(p.string_or("dtype", "float32")))};
    });
    register_executor(map, "uniform", [](const std::vector<Tensor>&, const Json& p, Backend backend, uint32_t seed, bool) -> std::vector<Tensor> {
      return {Tensor::uniform(integers(p.at("shape")), p.number_or("low", 0), p.number_or("high", 1), seed, backend, false, parse_dtype(p.string_or("dtype", "float32")))};
    });
    register_executor(map, "constant", [](const std::vector<Tensor>&, const Json& p, Backend backend, uint32_t, bool) -> std::vector<Tensor> {
      const Shape dims = integers(p.at("shape"));
      const DType dtype = parse_dtype(p.string_or("dtype", "float32"));
      std::vector<double> data;
      for (const Json& value : p.at("values").array()) {
        data.push_back(value.number());
      }
      return {cast(Tensor::from_double_data(dims, data, backend), dtype)};
    });
    register_executor(map, "rdiv_scalar", [](const std::vector<Tensor>& x, const Json& p, Backend backend, uint32_t, bool) -> std::vector<Tensor> {
      const Tensor& denominator = x.at(0);
      const double scalar_value = p.at("a").number();
      DeviceScope owner(backend, denominator.device());
      Tensor numerator;
      if (is_complex(denominator.dtype())) {
        const DType computation = denominator.dtype() == DType::Complex32 ? DType::Complex64 : denominator.dtype();
        numerator = cast(Tensor::from_complex_data({}, {{scalar_value, 0.0}}, backend, false, computation), denominator.dtype());
      } else if (denominator.dtype() == DType::Float64) {
        numerator = Tensor::from_double_data({}, {scalar_value}, backend);
      } else {
        const DType target = is_differentiable_float(denominator.dtype()) ? denominator.dtype() : DType::Float32;
        numerator = Tensor::from_data({}, {static_cast<float>(scalar_value)}, backend, false, target);
      }
      return {div(numerator, denominator)};
    });
    register_executor(map, "reshape", [](const std::vector<Tensor>& x, const Json& p, Backend, uint32_t, bool) -> std::vector<Tensor> {
      Shape dims = integers(p.at("shape"));
      for (size_t i = 0; i < dims.size(); ++i) {
        if (!dims[i]) {
          dims[i] = x.at(0).shape().at(i);
        }
      }
      return {reshape(x.at(0), dims)};
    });
    register_executor(map, "identity", [](const std::vector<Tensor>& x, const Json&, Backend, uint32_t, bool) -> std::vector<Tensor> {
      return {x.at(0)};
    });
    register_executor(map, "embedding", [](const std::vector<Tensor>& x, const Json&, Backend, uint32_t, bool) -> std::vector<Tensor> {
      const Tensor& ids = x.at(0);
      const Tensor& weight = x.at(1);
      if (weight.shape().size() != 2 ||
          (ids.dtype() != DType::Int32 && ids.dtype() != DType::Int64)) {
        throw std::invalid_argument("Embedding requires integer IDs and rank-two weights");
      }
      Shape dims = ids.shape();
      dims.push_back(weight.shape()[1]);
      return {reshape(index_select(weight, 0, reshape(ids, {-1})), dims)};
    });
    register_executor(map, "flatten", [](const std::vector<Tensor>& x, const Json& p, Backend, uint32_t, bool) -> std::vector<Tensor> {
      const Shape& dims = x.at(0).shape();
      int axis = p.int_or("axis", 1);
      if (axis < 0) {
        axis += int(dims.size());
      }
      if (axis < 0 || axis > int(dims.size())) {
        throw std::invalid_argument("Flatten axis out of range");
      }
      return {reshape(
          x[0],
          {int(shape_element_count(Shape(dims.begin(), dims.begin() + axis))),
           int(shape_element_count(Shape(dims.begin() + axis, dims.end())))})};
    });
    register_executor(map, "position_ids", [](const std::vector<Tensor>& x, const Json& p, Backend backend, uint32_t, bool) -> std::vector<Tensor> {
      const int length = x.at(0).shape().at(p.int_or("axis", 1));
      std::vector<int32_t> data(length);
      for (int i = 0; i < length; ++i) {
        data[i] = i;
      }
      return {Tensor::from_int_data({length}, data, backend)};
    });
    register_executor(map, "causal_mask", [](const std::vector<Tensor>& x, const Json& p, Backend backend, uint32_t, bool) -> std::vector<Tensor> {
      const int length = x.at(0).shape().at(p.int_or("axis", 1));
      // A mask returned by a graph is mutable. Never retain its storage across calls.
      return {mul(triu(Tensor::ones({1, 1, length, length}, backend), 1), -1e9f)};
    });
    register_executor(map, "scaled_dot_product_attention", [](const std::vector<Tensor>& x, const Json& p, Backend, uint32_t seed, bool training) -> std::vector<Tensor> {
      return {scaled_dot_product_attention(
          x.at(0), x.at(1), x.at(2), x.size() > 3 ? x[3] : Tensor{},
          training ? p.number_or("dropout_p", 0) : 0,
          p.bool_or("is_causal", p.bool_or("causal", false)),
          p.contains("scale") ? std::optional<double>(p.at("scale").number()) : std::nullopt,
          p.bool_or("enable_gqa", p.contains("causal")), seed)};
    });
    register_executor(map, "split_heads", [](const std::vector<Tensor>& x, const Json& p, Backend, uint32_t, bool) -> std::vector<Tensor> {
      const Shape& dims = x.at(0).shape();
      const int heads = p.at("heads").integer();
      if (dims.size() != 3 || heads <= 0 || dims[2] % heads) {
        throw std::invalid_argument("Invalid attention head geometry");
      }
      return {permute(reshape(x[0], {dims[0], dims[1], heads, dims[2] / heads}),
                      {0, 2, 1, 3})};
    });
    register_executor(map, "merge_heads", [](const std::vector<Tensor>& x, const Json&, Backend, uint32_t, bool) -> std::vector<Tensor> {
      const Shape& dims = x.at(0).shape();
      if (dims.size() != 4) {
        throw std::invalid_argument("MergeHeads requires rank four");
      }
      return {reshape(permute(x[0], {0, 2, 1, 3}),
                      {dims[0], dims[2], dims[1] * dims[3]})};
    });
#include "Layers/KernalBindings.inc"
    return map;
  }();
  auto found = table.find(type);
  if (found == table.end()) {
    throw std::invalid_argument("Missing kernal implementation: " + type);
  }
  return found->second;
}

std::vector<Tensor> execute_operation(const std::string& type,
                                      const std::vector<Tensor>& x,
                                      const Json& p, Backend backend,
                                      uint32_t seed, bool training) {
  return resolve_operation(type)(x, p, backend, seed, training);
}
}  // namespace elman::nn
