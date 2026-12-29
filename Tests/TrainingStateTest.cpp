#include "Core/tensor.h"
#include "Training/trainer.h"
#include "Training/DataLoader.h"
#include "Distributed/ProcessGroup.h"
#include "Layers/BatchNorm2d.h"
#include "IO/checkpoint.h"
#include "Models/ModuleModel.h"
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
using namespace elman;


namespace {
void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}
bool near(double a, double b, double tolerance = 2e-5) {
    return std::abs(a - b) <= tolerance;
}
// A scalar regression problem with a closed-form first SGD step.
class PairModel final : public Model
{
public:
    explicit PairModel(Backend backend, bool stochastic = false) :
        Model("Pair", "pair", backend, 1), stochastic_(stochastic)
    {
        constant_parameter("a", {1}, 0);
        constant_parameter("b", {1}, 0);
    }
    Shape sample_shape() const override { return {1}; }
    int output_classes() const override { return 1; }
    bool regression() const override { return true; }
    Tensor forward(const Tensor& input, bool training, uint32_t seed) override
    {
        const Tensor result = add(input, add(parameters_[0].value, parameters_[1].value));
        check(training || !result.requires_grad(), "Evaluation retained the training graph");
        return stochastic_ ? dropout(result, .25, seed, training) : result;
    }
private:
    bool stochastic_;
};

class ConstantData final : public BatchDataset
{
    const Shape sample_ = {1};
    float target_;
public:
    explicit ConstantData(float target) : target_(target) {}
    size_t size() const override { return 2; }
    const Shape& shape() const override { return sample_; }
    std::string fingerprint() const override { return std::to_string(target_); }
    TensorBatch batch(const std::vector<size_t>&, size_t, size_t count, Backend backend) const override
    {
        return {Tensor::zeros({int(count), 1}, backend),
                Tensor::from_data({int(count), 1}, std::vector<float>(count, target_), backend)};
    }
    Tensor loss(const Tensor& prediction, const Tensor& target) const override
    {
        return mse_loss(prediction, target);
    }
};

class ShiftedData final : public BatchDataset
{
    const Shape sample_ = {1, 1, 1};
public:
    size_t size() const override { return 4; }
    const Shape& shape() const override { return sample_; }
    std::string fingerprint() const override { return "shifted"; }
    TensorBatch batch(const std::vector<size_t>& order, size_t offset, size_t count, Backend backend) const override
    {
        const float samples[] = {-1, 1, 9, 11};
        std::vector<float> inputs;
        for (size_t i = 0; i < count; ++i)
        {
            inputs.push_back(samples[order.at(offset + i)]);
        }
        const Shape shape{int(count), 1, 1, 1};
        return {Tensor::from_data(shape, inputs, backend), Tensor::zeros(shape, backend)};
    }
    Tensor loss(const Tensor& prediction, const Tensor& target) const override
    {
        return mse_loss(prediction, target);
    }
};


void test_training(ProcessGroup& group, const std::filesystem::path& path, Backend backend) {
    std::filesystem::create_directories(path);
    PairModel model(backend);
    ConstantData data(1.f);
    ConstantData validation(0.4f);
    TrainingRun run;
    run.backend = backend;
    run.settings = Json::parse(R"({"steps":1,"batch_size":2,"optimizer":"sgd","learning_rate":0.1,"clip_grad_norm":0,"eval_every":1})");
    run.definition = Json::parse(R"({"name":"Pair"})");
    run.metrics = (path / "pair.json").string();
    run.checkpoint = (path / "latest.elman").string();
    run.best_checkpoint = (path / "best.elman").string();
    train_model(model, data, run, group, &validation);
    for (const Parameter& p : model.parameters()) {
        check(near(p.value.data().at(0), .2), "Data parallel addition counted an aliased gradient twice");
    }
    run.resume = run.checkpoint;
    if (group.rank() == 0) {
        run.best_checkpoint = (path / "restored_best.elman").string();
        std::filesystem::remove(run.best_checkpoint);
    } else {
        run.best_checkpoint.clear();
    }
    train_model(model, data, run, group, &validation);
    if (group.rank() == 0) {
        PairModel best(backend);
        load_checkpoint(run.best_checkpoint, best, run.definition);
        check(near(best.parameters()[0].value.data().at(0), .2), "Resume overwrote best");
        const Json report = Json::read(run.metrics);
        check(near(report.at("best_validation_loss").number(), 0) &&
              report.at("best_validation_step").integer() == 1 &&
              report.at("final_validation_loss").number() > .05, "Historical best metrics lost");
        // Simulate a v1 checkpoint with no validation history and a newer best
        // file on disk. The next save must preserve this history.
        TrainingState state;
        TrainingProgress progress;
        load_checkpoint(run.checkpoint, model, run.definition, &state, &progress, data.size());
        const Json metadata = Json::parse(progress.configuration);
        Json::Object legacy = Json::parse(metadata.at("settings").string()).object();
        for (const char* field : {"random_stream_version", "validation_dataset", "eval_batches", "eval_every"}) {
            legacy.erase(field);
        }
        progress.configuration = Json(legacy).dump(0);
        save_checkpoint(run.checkpoint, model, run.definition, state, &progress);
        state.step = 10;
        save_checkpoint(run.best_checkpoint, best, run.definition, state);
    }
    group.barrier();
    train_model(model, data, run, group, &validation);
    run.best_checkpoint.clear();
    train_model(model, data, run, group, &validation);
    if (group.rank() == 0) {
        const Json restored = Json::read(run.metrics);
        check(near(restored.at("best_validation_loss").number(), 0) &&
              restored.at("best_validation_step").integer() == 10,
              "Checkpoint did not persist the best validation metric");
    }
    TrainingRun replay = run;
    replay.resume.clear();
    replay.checkpoint = (path / "full.elman").string();
    replay.metrics = (path / "dropout.json").string();
    replay.steps = 8;
    PairModel full(backend, true);
    train_model(full, data, replay, group);
    PairModel split(backend, true);
    replay.checkpoint = (path / "split.elman").string();
    replay.steps = 3;
    train_model(split, data, replay, group);
    replay.resume = replay.checkpoint;
    replay.steps = 5;
    train_model(split, data, replay, group);
    for (size_t i = 0; i < split.parameters().size(); ++i) {
        check(full.parameters()[i].value.data() == split.parameters()[i].value.data(), "Stochastic resume changed weights");
    }
    ShiftedData shifted;
    ModuleModel bn("BN", "bn", backend, {1, 1, 1}, 1,
                   std::make_unique<nn::BatchNorm2d>(1, backend, 1e-5, 1.));
    TrainingRun norm;
    norm.backend = backend;
    norm.settings = Json::parse(R"({"steps":1,"batch_size":4,"optimizer":"sgd","learning_rate":0.1,"clip_grad_norm":0,"shuffle":false})");
    norm.definition = Json::parse(R"({"name":"BN"})");
    norm.metrics = (path / "bn.json").string();
    norm.checkpoint = (path / "bn.elman").string();
    train_model(bn, shifted, norm, group);
    if (group.rank() == 0) {
        load_checkpoint(norm.checkpoint, bn, norm.definition);
        const TensorBatch all = shifted.batch({0, 1, 2, 3}, 0, 4, backend);
        const double loss = shifted.loss(bn.forward(all.first, false), all.second).data().at(0);
        check(near(loss, Json::read(norm.metrics).at("final_eval_loss").number()), "Rank-local running statistics leaked into evaluation");
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 3, "Expected backend and artifact directory");
        const Backend backend = parse_backend(argv[1]);
        if (!backend_available(backend)) {
            return 77;
        }
        ProcessGroup group(process_group_environment());
        test_training(group, std::filesystem::u8path(argv[2]), backend);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
