#include "Models/Model.h"
#include "Models/GraphLanguage.h"
#include "Models/GraphSyntax.h"

#include <algorithm>
#include <fstream>
#include <set>
#include <stdexcept>

namespace elman {
namespace {
std::string normalize(std::string source) {
    if (source.compare(0, 3, "\xef\xbb\xbf") == 0)
        source.erase(0, 3);
    std::string normalized;
    normalized.reserve(source.size());
    for (size_t i = 0; i < source.size(); ++i) {
        if (source[i] == '\r') {
            normalized += '\n';
            if (i + 1 < source.size() && source[i + 1] == '\n')
                ++i;
        } else
            normalized += source[i];
    }
    return normalized;
}
Json finish(Json::Object bundle) {
    const auto program = language::compile(bundle);
    for (const auto& item : program.metadata.object())
        bundle[item.first] = item.second;
    return bundle;
}
void collect(const std::filesystem::path& path, const std::string& key, Json::Object& sources,
             std::vector<std::filesystem::path>& stack) {
    const auto canonical = std::filesystem::canonical(path);
    if (stack.size() >= 32 || std::find(stack.begin(), stack.end(), canonical) != stack.end())
        throw std::invalid_argument(path.u8string() + ":1:1: Cyclic or excessively deep import");
    if (sources.count(key))
        return;
    if (canonical.extension() != ".graph")
        throw std::invalid_argument("ElmanGraph models require the .graph extension");
    std::ifstream file(canonical, std::ios::binary);
    if (!file)
        throw std::invalid_argument("Cannot read graph source: " + canonical.u8string());
    std::string source((std::istreambuf_iterator<char>(file)), {});
    if (source.size() > 8 * 1024 * 1024 || sources.size() >= 128)
        throw std::invalid_argument("Graph source bundle size limit exceeded");
    // Accept a UTF-8 BOM from Windows editors.
    source = normalize(std::move(source));
    stack.push_back(canonical);
    const auto unit = language::syntax::parse(source, key);
    for (const auto& import : unit.imports) {
        auto relative = std::filesystem::u8path(import.path);
        if (relative.is_absolute() || relative.extension() != ".graph")
            import.location.fail("Imports require relative .graph paths");
        const auto imported_key =
            (std::filesystem::u8path(key).parent_path() / relative).lexically_normal().generic_u8string();
        collect(canonical.parent_path() / relative, imported_key, sources, stack);
    }
    stack.pop_back();
    sources[key] = source;
}
} // namespace

Json parse_model_definition(const std::string& source, const std::string& filename) {
    return finish({{"format", "elman.source"},
                   {"version", 1},
                   {"entry", filename},
                   {"sources", Json::Object{{filename, normalize(source)}}}});
}
Json read_model_definition(const std::filesystem::path& path) {
    Json::Object sources;
    std::vector<std::filesystem::path> stack;
    const auto key = path.filename().generic_u8string();
    collect(path, key, sources, stack);
    return finish({{"format", "elman.source"}, {"version", 1}, {"entry", key}, {"sources", sources}});
}
} // namespace elman
