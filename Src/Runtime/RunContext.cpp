#include "Runtime/RunContext.h"

#include "Core/Device.h"
#include "Models/GraphModel.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <utility>
#include "Text/CharacterTokenizer.h"

namespace elman {
namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::string resolve(const std::filesystem::path& base,
                    const std::string& path) {
  std::filesystem::path result = std::filesystem::path(path);
  if (result.is_relative()) {
    result = base / result;
  }
  return std::filesystem::absolute(result).lexically_normal().string();
}

}  // namespace

Configuration::Configuration(const std::string& path,
                             const RunOptions& options, int cuda_device) {
  directory = std::filesystem::absolute(path).parent_path();
  json = Json::read(path);
  require(json.at("format").string() == "elman.training" &&
              json.at("version").integer() == 1,
          "Unsupported training configuration format/version");
  definition = read_model_definition(resolve(directory, json.at("model").string()));
  backend =
      parse_backend(options.backend.empty() ? json.string_or("backend", "cpu")
                                            : options.backend);
  require(backend_available(backend),
          "Requested backend is unavailable: " + backend_name(backend));
  int seed_value = json.at("training").int_or("seed", 42);
  require(seed_value >= 0, "Seed must be non-negative");
  seed = static_cast<uint32_t>(seed_value);
  DeviceScope device(backend, backend == Backend::CUDA && cuda_device >= 0
                                  ? cuda_device : current_device(backend));
  model = create_model(definition, backend, seed);
  require(json.at("model_name").string() == model->name(),
          "Training model_name does not match model definition");
}

std::string Configuration::output(const std::string& key,
                                  const std::string& fallback) const {
  return resolve(directory, json.contains("output")
                                ? json.at("output").string_or(key, fallback)
                                : fallback);
}

Shape training_sample_shape(const Model& model, const Json& data) {
  Shape declared = model.sample_shape(), result = declared;
  const auto* graph = dynamic_cast<const GraphModel*>(&model);
  if (graph) require(graph->program().inputs.size() == 1 && graph->program().outputs.size() == 1,
                     "Dataset training requires a single-input, single-output graph");
  if (data.contains("sample_shape")) {
    result.clear();
    for (const auto& value : data.at("sample_shape").array()) result.push_back(value.integer());
  }
  if (data.contains("sequence_length")) {
    require(model.language() && declared.size() == 1, "sequence_length requires a rank-two language input");
    const int length = data.at("sequence_length").integer();
    require(!data.contains("sample_shape") || result == Shape{length}, "sample_shape and sequence_length disagree");
    result = {length};
  }
  require(result.size() == declared.size(), "Dataset sample_shape rank mismatch (omit the batch dimension)");
  for (size_t i = 0; i < result.size(); ++i) {
    require(result[i] > 0, "Dynamic graph inputs require positive data.sample_shape or sequence_length");
    require(declared[i] == -1 || declared[i] == result[i], "Dataset sample_shape differs from a fixed input dimension");
    if (graph) {
      const auto& maximum = graph->program().inputs[0].max_shape;
      require(maximum.empty() || maximum[i + 1] == -1 || result[i] <= maximum[i + 1],
              "Dataset sample_shape exceeds the graph max_shape");
    }
  }
  return result;
}

int sampling_context_length(const Model& model, const Json& sampling) {
  Shape shape = model.sample_shape();
  require(model.language() && shape.size() == 1, "Sampling requires a rank-two language input");
  int bound = shape[0];
  if (const auto* graph = dynamic_cast<const GraphModel*>(&model)) {
    require(graph->program().inputs.size() == 1, "Sampling requires a single input");
    const auto& maximum = graph->program().inputs[0].max_shape;
    if (bound == -1 && !maximum.empty()) bound = maximum[1];
  }
  const int length = sampling.int_or("context_length", bound);
  require(length > 0 && (bound == -1 || length <= bound),
          "Sampling requires a positive context_length within graph bounds");
  return length;
}

Dataset::Dataset(const Configuration& config, bool validation) {
  const Json& settings = config.json.at("data");
  sample_shape = training_sample_shape(*config.model, settings);
  language = config.model->language();
  regression = config.model->regression();
  classes = config.model->output_classes();
  if (settings.at("format").string() == "character_text") {
    require(language && sample_shape.size() == 1, "Character text requires a language model");
    CharacterTokenizer tokenizer(config.definition.at("tokenizer"));
    require(tokenizer.size() == size_t(classes), "Character vocabulary does not match model output");
    const std::string path = resolve(config.directory, settings.at("path").string());
    std::ifstream input(path, std::ios::binary);
    require(bool(input), "Cannot open dataset: " + path);
    const std::string text((std::istreambuf_iterator<char>(input)), {});
    require(!input.bad(), "Dataset read failed");
    auto all = tokenizer.encode(text);
    const double fraction = settings.number_or("train_fraction", 0.9);
    require(fraction > 0 && fraction < 1, "train_fraction must be between zero and one");
    const size_t split = size_t(all.size() * fraction);
    const bool held_out = validation || settings.string_or("split", "train") == "validation";
    require(settings.string_or("split", "train") == "train" ||
                settings.string_or("split", "train") == "validation", "Unknown dataset split");
    tokens.assign(all.begin() + (held_out ? split : 0), all.begin() + (held_out ? all.size() : split));
    require(tokens.size() > size_t(sample_shape[0]), "Text split is shorter than one training window");
    token_samples = tokens.size() - sample_shape[0];
    const int limit = settings.int_or("limit_samples", 0);
    require(limit >= 0, "limit_samples must be non-negative");
    if (limit) token_samples = std::min(token_samples, size_t(limit));
    return;
  }
  require(!validation, "Validation split requires character_text data");
  const std::string format =
      regression                                              ? "regression_csv"
      : language                                              ? "token_csv"
      : sample_shape.size() == 1 ? "tabular_csv"
                                                              : "image_csv";
  require(settings.at("format").string() == format,
          "Dataset format does not match model architecture");
  std::string path = resolve(config.directory, settings.at("path").string());
  std::ifstream input(path);
  require(static_cast<bool>(input), "Cannot open dataset: " + path);
  int limit = settings.int_or("limit_samples", 0);
  require(limit >= 0, "limit_samples must be non-negative");
  size_t sample_size = 1;
  for (int dimension : sample_shape) {
    sample_size *= static_cast<size_t>(dimension);
  }

  std::string line;
  size_t line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    size_t first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos || line[first] == '#') {
      continue;
    }
    std::vector<float> row;
    size_t begin = 0;
    while (begin <= line.size()) {
      size_t comma = line.find(',', begin);
      std::string field = line.substr(
          begin, comma == std::string::npos ? comma : comma - begin);
      size_t consumed = 0;
      float value;
      try {
        value = std::stof(field, &consumed);
      } catch (const std::exception&) {
        throw std::runtime_error("Invalid dataset number at line " +
                                 std::to_string(line_number));
      }
      require(field.find_first_not_of(" \t\r", consumed) == std::string::npos &&
                  std::isfinite(value),
              "Invalid dataset number at line " + std::to_string(line_number));
      row.push_back(value);
      if (comma == std::string::npos) {
        break;
      }
      begin = comma + 1;
    }
    const size_t target_columns = regression ? size_t(classes) : 1;
    require(row.size() == sample_size + target_columns,
            "Dataset line " + std::to_string(line_number) + " requires " +
                std::to_string(sample_size + target_columns) + " values");
    if (language) {
      for (float token : row) {
        require(token >= 0 && token < classes && std::floor(token) == token,
                "Token ID outside vocabulary at dataset line " +
                    std::to_string(line_number));
      }
      inputs.emplace_back(row.begin(), row.end() - 1);
      targets.emplace_back(row.begin() + 1, row.end());
    } else if (regression) {
      targets.emplace_back(row.begin(), row.begin() + classes);
      inputs.emplace_back(row.begin() + classes, row.end());
    } else {
      require(row[0] >= 0 && row[0] < classes && std::floor(row[0]) == row[0],
              "Invalid target class at dataset line " +
                  std::to_string(line_number));
      inputs.emplace_back(row.begin() + 1, row.end());
      targets.push_back({row[0]});
    }
    if (limit && inputs.size() >= static_cast<size_t>(limit)) {
      break;
    }
  }
  require(!inputs.empty(), "Dataset contains no samples");
  require(input.eof() || static_cast<bool>(input), "Dataset read failed");
}

std::string Dataset::fingerprint() const {
  uint64_t hash = 14695981039346656037ull;
  for (int32_t token : tokens) {
    for (int shift = 0; shift < 32; shift += 8)
      hash = (hash ^ uint8_t(uint32_t(token) >> shift)) * 1099511628211ull;
  }
  for (const std::vector<std::vector<float>>* rows : {&inputs, &targets}) {
    for (const std::vector<float>& row : *rows) {
      for (float value : row) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int shift = 0; shift < 32; shift += 8) {
          hash = (hash ^ uint8_t(bits >> shift)) * 1099511628211ull;
        }
      }
    }
  }
  return std::to_string(hash);
}

TensorBatch Dataset::batch(const std::vector<size_t>& order,
                                         size_t offset, size_t count,
                                         Backend backend) const {
  if (!tokens.empty()) {
    std::vector<int32_t> x, y;
    const size_t length = size_t(sample_shape[0]);
    x.reserve(count * length);
    y.reserve(count * length);
    for (size_t i = 0; i < count; ++i) {
      const size_t start = order.at((offset + i) % order.size());
      require(start < token_samples, "Text window outside dataset");
      x.insert(x.end(), tokens.begin() + start, tokens.begin() + start + length);
      y.insert(y.end(), tokens.begin() + start + 1, tokens.begin() + start + length + 1);
    }
    return {Tensor::from_int_data({int(count), int(length)}, x, backend),
            Tensor::from_int_data({int(count * length)}, y, backend)};
  }
  std::vector<float> input_values;
  std::vector<float> target_values;
  input_values.reserve(count * inputs[0].size());
  target_values.reserve(count * targets[0].size());
  for (size_t i = 0; i < count; ++i) {
    size_t index = order[(offset + i) % order.size()];
    input_values.insert(input_values.end(), inputs[index].begin(),
                        inputs[index].end());
    target_values.insert(target_values.end(), targets[index].begin(),
                         targets[index].end());
  }
  Shape shape = sample_shape;
  shape.insert(shape.begin(), static_cast<int>(count));
  return {Tensor::from_data(shape, input_values, backend, false,
                            language ? DType::Int32 : DType::Float32),
          Tensor::from_data(regression
                                ? Shape{static_cast<int>(count), classes}
                                : Shape{static_cast<int>(target_values.size())},
                            target_values, backend, false,
                            regression ? DType::Float32 : DType::Int32)};
}

Tensor Dataset::loss(const Tensor& prediction, const Tensor& target) const {
  return regression ? mse_loss(prediction, target)
                    : classification_loss(prediction, target, classes);
}

Tensor classification_loss(const Tensor& logits, const Tensor& targets,
                           int classes) {
  return cross_entropy(
      reshape(logits, {static_cast<int>(logits.numel() / classes), classes}),
      targets);
}

}  // namespace elman
