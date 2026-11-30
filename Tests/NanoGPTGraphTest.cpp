#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "Distributed/ProcessGroup.h"
#include "IO/Checkpoint.h"
#include "Models/GraphModel.h"
#include "Runtime/RunContext.h"
#include "Training/Trainer.h"

using namespace elman;
namespace {
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
void write(const std::filesystem::path& path, const std::string& text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary);
    file << text;
    check(bool(file), "Cannot write nanoGPT fixture");
}
void replace(std::string& text, const std::string& before, const std::string& after) {
    const auto at = text.find(before);
    check(at != std::string::npos, "Shipped model constant changed; update the training fixture");
    text.replace(at, before.size(), after);
}
void run(Backend backend, const std::filesystem::path& directory, const std::filesystem::path& models) {
    for (const auto& name : {"AlexNet", "GPT2", "LinearRegression", "LogisticRegression", "NanoGPT"}) {
        const auto definition = read_model_definition(models / (std::string(name) + ".graph"));
        const auto program = language::compile(definition);
        check(!program.nodes.empty(), "Shipped graph did not compile");
    }
    auto bundle = read_model_definition(models / "NanoGPT.graph");
    const auto entry = bundle.at("entry").string();
    auto source = bundle.at("sources").at(entry).string();
    replace(source, "const context_length = 256;", "const context_length = 8;");
    replace(source, "const embedding_dim = 384;", "const embedding_dim = 16;");
    replace(source, "const num_heads = 6;", "const num_heads = 2;");
    replace(source, "const num_layers = 6;", "const num_layers = 1;");
    replace(source, "const dropout = 0.2;", "const dropout = 0.0;");
    for (const auto& item : bundle.at("sources").object())
        write(directory / item.first, item.first == entry ? source : item.second.string());
    std::string text;
    for (int i = 0; i < 100; ++i)
        text += "To be, or not to be: that is the question.\n";
    write(directory / "text.txt", text);
    Json settings = Json::Object{{"steps", 24},
                                 {"batch_size", 4},
                                 {"optimizer", "adamw"},
                                 {"learning_rate", 0.02},
                                 {"weight_decay", 0.01},
                                 {"seed", 1337},
                                 {"log_every", 12},
                                 {"eval_every", 12},
                                 {"eval_batches", 2},
                                 {"kernal_fusion", true},
                                 {"kernal_fusion_verify", true},
                                 {"kernal_fusion_cache", (directory / "fusion").string()}};
    const auto config_path = directory / "training.json";
    Json(Json::Object{{"format", "elman.training"},
                      {"version", 1},
                      {"model_name", "nanoGPT"},
                      {"model", "NanoGPT.graph"},
                      {"backend", backend_name(backend)},
                      {"training", settings},
                      {"data", Json::Object{{"format", "character_text"},
                                            {"path", "text.txt"},
                                            {"sequence_length", 8},
                                            {"limit_samples", 48},
                                            {"train_fraction", 0.9}}}})
        .write(config_path.string());
    Configuration configuration(config_path.string(), {});
    Dataset training(configuration), validation(configuration, true);
    ProcessGroup group({});
    TrainingRun run;
    run.definition = configuration.definition;
    run.settings = settings;
    run.backend = backend;
    run.seed = configuration.seed;
    run.checkpoint = (directory / "nano.elman").string();
    run.best_checkpoint = (directory / "best.elman").string();
    run.metrics = (directory / "metrics.json").string();
    run.graph = (directory / "autograd.json").string();
    const auto initial_weight = configuration.model->parameters()[0].value.data();
    check(train_model(*configuration.model, training, run, group, &validation) == 0, "nanoGPT training failed");
    const auto metrics = Json::read(run.metrics);
    check(metrics.at("final_eval_loss").number() < metrics.at("initial_eval_loss").number() * 0.8,
          "nanoGPT did not learn");
    check(metrics.at("final_validation_loss").number() < metrics.at("initial_validation_loss").number(),
          "Held-out loss did not improve");
    check(configuration.model->parameters()[0].value.data() != initial_weight, "Tied token weights did not train");
    check(std::filesystem::file_size(run.graph) > 100, "Autograd graph was not exported");
    if (backend != Backend::CPU) {
        check(metrics.at("fusion_launches").number() > 0, "nanoGPT did not use fusion");
        check(metrics.at("fusion_verified").number() > 0, "nanoGPT fusion was not verified");
        check(metrics.at("fusion_compile_failures").number() == 0, "nanoGPT fusion compilation failed");
    }
    const auto input = Tensor::from_int_data({1, 8}, {0, 1, 2, 3, 4, 5, 6, 7}, backend);
    const auto logits = configuration.model->forward(input, false).data();
    auto restored = create_model(configuration.definition, backend, 55);
    TrainingState state;
    load_checkpoint(run.checkpoint, *restored, configuration.definition, &state);
    check(state.step == 24, "Checkpoint did not retain optimizer progress");
    check(restored->forward(input, false).data() == logits, "nanoGPT checkpoint inference changed logits");
    for (const auto& p : restored->parameters())
        for (auto value : p.value.data())
            check(std::isfinite(value), "Non-finite trained parameter");
    run.resume = run.checkpoint;
    run.steps = 2;
    run.metrics = (directory / "resume_metrics.json").string();
    check(train_model(*restored, training, run, group, &validation) == 0, "nanoGPT resume failed");
    check(Json::read(run.metrics).at("steps").integer() == 26, "Resume lost optimizer steps");
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("Expected backend, artifact directory and model directory");
        const auto backend = parse_backend(argv[1]);
        if (!backend_available(backend))
            return 77;
        run(backend, std::filesystem::absolute(argv[2]), std::filesystem::absolute(argv[3]));
        std::cout << "Shipped ElmanGraph models compile; nanoGPT training, validation, fusion and resume passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
