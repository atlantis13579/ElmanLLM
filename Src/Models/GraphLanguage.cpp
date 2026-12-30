#include "Models/GraphLanguage.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <set>
#include <stdexcept>

#include "Layers/GraphModule.h"
#include "Models/GraphSyntax.h"

namespace elman::language {
namespace {
using namespace syntax;
struct Value {
    Json constant;
    std::vector<std::string> tensors;
    bool tensor() const { return !tensors.empty(); }
    const std::string& single(const Location& at) const {
        if (tensors.size() != 1)
            at.fail("Expected one Tensor");
        return tensors[0];
    }
};
using Environment = std::map<std::string, Value>;

Environment builtins() {
    Environment values;
    values["true"].constant = true;
    values["false"].constant = false;
    values["none"].constant = Json{};
    for (const DType& type : all_dtypes()) {
        values[dtype_name(type)].constant = dtype_name(type);
    }
#define ELMAN_DTYPE(symbol, name, kind, bits) values[#symbol].constant = name;
#include "Core/DTypes.inc"
#undef ELMAN_DTYPE
    return values;
}

struct Module {
    std::string path;
    Unit unit;
    Environment globals;
    std::map<std::string, std::string> imports;
    std::map<std::string, const Function*> functions;
};
class ModuleScope {
  public:
    ModuleScope(Module*& current, Module* next) : current_(current), previous_(current) { current_ = next; }
    ~ModuleScope() { current_ = previous_; }

  private:
    Module*& current_;
    Module* previous_;
};
class Compiler {
  public:
    Compiler() : builtin_values_(builtins()) {}
    Program run(const Json& bundle) {
        if (bundle.at("format").string() != "elman.source" || bundle.at("version").integer() != 1)
            throw std::invalid_argument("Expected an ElmanGraph source bundle");
        const auto entry = bundle.at("entry").string();
        load(entry, bundle.at("sources"));
        current_module_ = &modules_.at(entry);
        auto& globals = current_module_->globals;
        const auto main = current_module_->functions.find("main");
        if (main == current_module_->functions.end())
            throw std::invalid_argument(entry + ":1:1: Missing function main");
        const auto& function = *main->second;
        if (function.arguments.empty() || function.results.empty())
            function.location.fail("main requires explicit Tensor inputs and outputs");
        Environment environment = globals;
        for (const auto& arg : function.arguments) {
            if (arg.optional || arg.variadic)
                arg.location.fail("main inputs cannot have defaults or be variadic");
            Port port = port_type(arg, environment);
            port.value = "%" + arg.name;
            environment[arg.name] = Value{Json{}, {port.value}};
            program_.inputs.push_back(std::move(port));
        }
        std::set<std::string> output_names;
        for (const auto& arg : function.results) {
            if (!output_names.insert(arg.name).second)
                arg.location.fail("Duplicate output: " + arg.name);
            program_.outputs.push_back(port_type(arg, globals));
        }
        stack_.push_back(entry + "::main");
        auto result = statements(function.body, environment, "", function.results.size());
        stack_.pop_back();
        if (result.tensors.size() != program_.outputs.size())
            function.location.fail("main return count differs from its output signature");
        for (size_t i = 0; i < result.tensors.size(); ++i)
            program_.outputs[i].value = result.tensors[i];
        Json::Object metadata{{"name", "Graph"}, {"architecture", "graph"}, {"task", "regression"}};
        const auto& last = program_.outputs.front().shape;
        metadata["output_features"] = !last.empty() && last.back() > 0 ? last.back() : 1;
        const auto& unit = current_module_->unit;
        if (!unit.metadata.kind.empty()) {
            const auto& declaration = unit.metadata;
            std::set<std::string> seen;
            for (size_t i = 0; i < declaration.args.size(); ++i) {
                const auto& key = declaration.keys[i];
                if (!seen.insert(key).second)
                    declaration.location.fail("Duplicate model attribute: " + key);
                if (key != "name" && key != "architecture" && key != "task" && key != "output_features" &&
                    key != "characters")
                    declaration.location.fail("Unknown model attribute: " + key);
                auto value = evaluate(declaration.args[i], globals);
                if (value.tensor())
                    declaration.location.fail("Model attributes must be constants");
                if (key == "characters")
                    metadata["tokenizer"] = Json::Object{{"type", "character"}, {"characters", value.constant}};
                else
                    metadata[key] = value.constant;
            }
        }
        if (metadata.at("name").string().empty())
            function.location.fail("Model name cannot be empty");
        const auto task = metadata.at("task").string();
        if (task != "regression" && task != "classification" && task != "language_modeling")
            function.location.fail("Unknown model task: " + task);
        if (metadata.at("output_features").integer() < (task == "regression" ? 1 : 2))
            function.location.fail("Invalid output_features");
        program_.metadata = metadata;
        return std::move(program_);
    }

    Json constant(const Expr& expr) {
        auto value = evaluate(expr, builtin_values_);
        if (value.tensor())
            expr.location.fail("Expected compile-time constant");
        return value.constant;
    }

  private:
    void validate_body(const std::vector<Statement>& body, const Location& at, bool loop) {
        if (!loop && (body.empty() || body.back().kind != "return"))
            at.fail("Function must end with return");
        for (size_t i = 0; i < body.size(); ++i) {
            const auto& statement = body[i];
            if (statement.kind == "return" && (loop || i + 1 != body.size()))
                statement.location.fail(loop ? "Return inside a compile-time loop is not supported"
                                             : "Unreachable statement after return");
            if (statement.kind == "for")
                validate_body(statement.body, statement.location, true);
        }
    }
    void validate_function(const Function& function) {
        if (function.external)
            function.location.fail("Extern declarations belong to the built-in catalog");
        std::set<std::string> names;
        bool optional = false;
        for (const auto& arg : function.arguments) {
            if (!names.insert(arg.name).second)
                arg.location.fail("Duplicate argument: " + arg.name);
            if (current_module_->imports.count(arg.name))
                arg.location.fail("Argument shadows import alias: " + arg.name);
            if (arg.variadic)
                arg.location.fail("User functions cannot have variadic arguments");
            if (!arg.keyword && optional && !arg.optional)
                arg.location.fail("Required argument follows a default");
            optional |= arg.optional && !arg.keyword;
        }
        names.clear();
        for (const auto& output : function.results) {
            if (output.optional || output.variadic || output.keyword)
                output.location.fail("Return ports cannot have defaults or modifiers");
            if (!names.insert(output.name).second)
                output.location.fail("Duplicate output: " + output.name);
            if (output.type.text != "Tensor")
                output.location.fail("Functions return Tensors");
        }
        validate_body(function.body, function.location, false);
    }
    void assertion(const Statement& statement, Environment& environment) {
        const auto& expr = statement.expression;
        if (expr.kind != "call" || expr.text != "assert" || expr.args.empty() || expr.args.size() > 2)
            statement.location.fail("Expected assert(condition) or assert(condition, message)");
        for (const auto& key : expr.keys)
            if (!key.empty())
                statement.location.fail("assert arguments must be positional");
        try {
            auto result = evaluate(expr.args[0], environment);
            if (result.tensor())
                statement.location.fail("assert requires a compile-time boolean, not a Tensor");
            std::string message = "Compile-time assertion failed";
            if (expr.args.size() == 2) {
                auto detail = evaluate(expr.args[1], environment);
                if (detail.tensor())
                    statement.location.fail("Assertion message must be a constant string");
                message += ": " + detail.constant.string();
            }
            if (!result.constant.boolean())
                statement.location.fail(message);
        } catch (const syntax::Error&) {
            throw;
        } catch (const std::exception& error) {
            statement.location.fail(error.what());
        }
    }
    void load(const std::string& path, const Json& sources) {
        if (std::find(import_stack_.begin(), import_stack_.end(), path) != import_stack_.end())
            throw std::invalid_argument(path + ":1:1: Cyclic import");
        if (modules_.count(path))
            return;
        if (import_stack_.size() >= 32)
            throw std::invalid_argument(path + ":1:1: Import nesting limit exceeded");
        if (!sources.contains(path))
            throw std::invalid_argument(path + ":1:1: Missing imported source");
        import_stack_.push_back(path);
        auto& module = modules_[path];
        module.path = path;
        module.unit = syntax::parse(sources.at(path).string(), path);
        module.globals = builtin_values_;
        ModuleScope scope(current_module_, &module);
        for (const auto& import : module.unit.imports) {
            const auto relative = std::filesystem::u8path(import.path);
            if (relative.is_absolute() || relative.extension() != ".graph")
                import.location.fail("Imports require relative .graph paths");
            const auto imported =
                (std::filesystem::u8path(path).parent_path() / relative).lexically_normal().generic_u8string();
            const auto alias = import.alias.empty() ? relative.stem().u8string() : import.alias;
            if (alias.empty() ||
                !std::all_of(alias.begin(), alias.end(), [](unsigned char c) { return std::isalnum(c) || c == '_'; }) ||
                std::isdigit(static_cast<unsigned char>(alias.front())) || alias == "elman" ||
                module.globals.count(alias))
                import.location.fail("Invalid or reserved import alias: " + alias);
            if (!module.imports.emplace(alias, imported).second)
                import.location.fail("Duplicate import alias: " + alias);
            load(imported, sources);
        }
        for (const auto& function : module.unit.functions) {
            if (module.globals.count(function.name) || module.imports.count(function.name) ||
                !module.functions.emplace(function.name, &function).second)
                function.location.fail("Duplicate or reserved module name: " + function.name);
            validate_function(function);
        }
        for (const auto& statement : module.unit.initializers) {
            if (statement.kind == "assert") {
                assertion(statement, module.globals);
                continue;
            }
            const auto& name = statement.names[0];
            if (module.globals.count(name) || module.imports.count(name) || module.functions.count(name))
                statement.location.fail("Duplicate module name: " + name);
            auto value = evaluate(statement.expression, module.globals);
            if (value.tensor())
                statement.location.fail("Module constants cannot allocate tensors");
            if (!statement.type.kind.empty()) {
                Argument declaration;
                declaration.location = statement.location;
                declaration.type = statement.type;
                check_type(declaration, value, module.globals);
            }
            module.globals[name] = std::move(value);
        }
        if (import_stack_.size() > 1 && !module.unit.metadata.kind.empty())
            module.unit.metadata.location.fail("Only the entry file may declare model metadata");
        import_stack_.pop_back();
    }
    std::pair<Module*, std::string> member(const std::string& name, const Location& at) {
        Module* owner = current_module_;
        size_t start = 0;
        for (size_t end; (end = name.find('.', start)) != std::string::npos; start = end + 1) {
            if (!owner)
                at.fail("No module scope for: " + name);
            const auto alias = name.substr(start, end - start);
            auto found = owner->imports.find(alias);
            if (found == owner->imports.end())
                at.fail("Unknown module alias: " + alias);
            owner = &modules_.at(found->second);
        }
        return {owner, name.substr(start)};
    }
    std::string unique(const std::string& hint) {
        auto& count = names_[hint];
        return hint + "_" + std::to_string(count++);
    }
    Value emit(const std::string& operation, const std::vector<std::string>& inputs, const Json& attributes,
               size_t outputs, const std::string& hint, const Location& at) {
        if (program_.nodes.size() >= 100000)
            at.fail("Expanded graph node limit exceeded");
        nn::validate_operation(operation, attributes, inputs.size(), outputs);
        Node node;
        node.name = unique(hint.empty() ? "tmp" : hint);
        node.operation = operation;
        node.inputs = inputs;
        node.attributes = attributes;
        Value result;
        for (size_t i = 0; i < outputs; ++i)
            result.tensors.push_back("%" + node.name + ":" + std::to_string(i));
        node.outputs = result.tensors;
        program_.nodes.push_back(std::move(node));
        return result;
    }
    Value evaluate(const Expr& expr, Environment& environment, const std::string& hint = "", size_t expected = 0) {
        if (++evaluation_depth_ > 128)
            expr.location.fail("Evaluation nesting limit exceeded");
        try {
            auto value = evaluate_inner(expr, environment, hint, expected);
            --evaluation_depth_;
            return value;
        } catch (const syntax::Error&) {
            --evaluation_depth_;
            throw;
        } catch (const std::exception& error) {
            --evaluation_depth_;
            expr.location.fail(error.what());
        }
    }
    Value evaluate_inner(const Expr& expr, Environment& environment, const std::string& hint, size_t expected) {
        const auto& at = expr.location;
        if (expr.kind == "literal")
            return {expr.literal};
        if (expr.kind == "name") {
            auto found = environment.find(expr.text);
            if (found != environment.end())
                return found->second;
            if (expr.text.find('.') != std::string::npos) {
                auto resolved = member(expr.text, at);
                auto value = resolved.first->globals.find(resolved.second);
                if (value != resolved.first->globals.end() && !builtin_values_.count(resolved.second))
                    return value->second;
            }
            at.fail("Undefined name: " + expr.text);
        }
        if (expr.kind == "array" || expr.kind == "tuple") {
            Value result;
            Json::Array constants;
            for (const auto& arg : expr.args) {
                auto value = evaluate(arg, environment);
                if (value.tensor())
                    result.tensors.insert(result.tensors.end(), value.tensors.begin(), value.tensors.end());
                else
                    constants.push_back(value.constant);
            }
            if (result.tensor() && (!constants.empty() || expr.kind == "array"))
                at.fail("Tensor tuples cannot contain constants; arrays are compile-time values");
            result.constant = constants;
            return result;
        }
        if (expr.kind == "unary") {
            auto value = evaluate(expr.args[0], environment);
            if (expr.text == "not") {
                if (value.tensor())
                    at.fail("not requires a compile-time boolean");
                return {Json(!value.constant.boolean())};
            }
            if (expr.text == "+") {
                if (!value.tensor())
                    value.constant.number();
                return value;
            }
            if (value.tensor())
                return emit("mul_scalar", {value.single(at)}, Json::Object{{"b", -1}}, 1, hint, at);
            return {Json(-value.constant.number())};
        }
        if (expr.kind == "binary") {
            auto a = evaluate(expr.args[0], environment);
            const auto& op = expr.text;
            if (op == "and" || op == "or") {
                if (a.tensor())
                    at.fail("Boolean expressions require compile-time constants");
                const bool left = a.constant.boolean();
                if ((op == "and" && !left) || (op == "or" && left))
                    return {Json(left)};
                auto right = evaluate(expr.args[1], environment);
                if (right.tensor())
                    at.fail("Boolean expressions require compile-time constants");
                return {Json(right.constant.boolean())};
            }
            auto b = evaluate(expr.args[1], environment);
            if (op == "==" || op == "!=" || op == "<" || op == ">" || op == "<=" || op == ">=" || op == "%") {
                if (a.tensor() || b.tensor())
                    at.fail("Comparison and remainder operators require compile-time constants");
                if (op == "==" || op == "!=") {
                    const bool equal = a.constant == b.constant;
                    return {Json(op == "==" ? equal : !equal)};
                }
                if (op == "%") {
                    const int64_t x = a.constant.integer(), y = b.constant.integer();
                    if (y == 0)
                        at.fail("Remainder by zero");
                    return {Json(int(x % y))};
                }
                const auto x = a.constant.number(), y = b.constant.number();
                return {Json(op == "<" ? x < y : op == ">" ? x > y : op == "<=" ? x <= y : x >= y)};
            }
            if (!a.tensor() && !b.tensor()) {
                const auto x = a.constant.number(), y = b.constant.number();
                double result = 0;
                if (op == "+")
                    result = x + y;
                else if (op == "-")
                    result = x - y;
                else if (op == "*")
                    result = x * y;
                else if (op == "/" && y != 0)
                    result = x / y;
                else
                    at.fail("Invalid constant arithmetic");
                if (!std::isfinite(result))
                    at.fail("Non-finite constant expression");
                return {Json(result)};
            }
            const auto operation = op == "+"   ? "add"
                                   : op == "-" ? "sub"
                                   : op == "*" ? "mul"
                                   : op == "/" ? "div"
                                               : "matmul";
            if (a.tensor() && b.tensor())
                return emit(operation, {a.single(at), b.single(at)}, Json::Object{}, 1, hint, at);
            if (op == "@")
                at.fail("Matrix multiplication requires two tensors");
            if (!a.tensor()) {
                if (op == "+" || op == "*")
                    std::swap(a, b);
                else if (op == "-") {
                    b = emit("mul_scalar", {b.single(at)}, Json::Object{{"b", -1}}, 1, hint + "_neg", at);
                    return emit("add_scalar", {b.single(at)}, Json::Object{{"b", a.constant}}, 1, hint, at);
                } else {
                    return emit("rdiv_scalar", {b.single(at)}, Json::Object{{"a", a.constant}}, 1, hint, at);
                }
            }
            return emit(std::string(operation) + "_scalar", {a.single(at)}, Json::Object{{"b", b.constant}}, 1, hint,
                        at);
        }
        if (expr.kind != "call")
            at.fail("Expected an expression");
        std::vector<Value> args;
        std::set<std::string> keys;
        for (size_t i = 0; i < expr.args.size(); ++i) {
            if (!expr.keys[i].empty() && !keys.insert(expr.keys[i]).second)
                at.fail("Duplicate argument: " + expr.keys[i]);
            args.push_back(evaluate(expr.args[i], environment));
        }
        if (expr.text == "sqrt") {
            if (args.size() != 1 || !expr.keys[0].empty() || args[0].tensor())
                at.fail("sqrt expects one numeric constant; use elman.sqrt for tensors");
            auto result = std::sqrt(args[0].constant.number());
            if (!std::isfinite(result))
                at.fail("Invalid square root");
            return {Json(result)};
        }
        if (current_module_ && expr.text.rfind("elman.", 0) != 0) {
            const auto dot = expr.text.find('.');
            if (dot == std::string::npos || current_module_->imports.count(expr.text.substr(0, dot))) {
                const auto resolved = member(expr.text, at);
                const auto function = resolved.first->functions.find(resolved.second);
                if (function != resolved.first->functions.end())
                    return call(*resolved.first, *function->second, expr, args, hint, expected);
                if (dot != std::string::npos)
                    at.fail("Unknown module function: " + expr.text);
            }
        }
        return native(expr, args, hint, expected);
    }

    Value native(const Expr& expr, const std::vector<Value>& args, const std::string& hint, size_t expected) {
        const auto& at = expr.location;
        auto name = expr.text.rfind("elman.", 0) == 0 ? expr.text.substr(6) : expr.text;
        for (size_t pos = 0; (pos = name.find('.', pos)) != std::string::npos; pos += 2)
            name.replace(pos, 1, "::");
        const auto& entries = nn::kernal_catalog().at("entries");
        if (!entries.contains(name))
            at.fail("Unknown function or exported operator: " + expr.text);
        const auto& spec = entries.at(name);
        const auto& ports = spec.at("inputs").array();
        std::map<size_t, std::vector<std::string>> operands;
        std::set<size_t> explicit_none;
        Json::Object attributes;
        size_t positional = 0;
        for (size_t i = 0; i < args.size(); ++i) {
            const std::string& key = expr.keys[i];
            if (!key.empty() && spec.at("config").contains(key)) {
                if (args[i].tensor()) {
                    at.fail("Operator configuration must be constant: " + key);
                }
                attributes[key] = args[i].constant;
                continue;
            }
            size_t index = positional;
            if (key.empty()) {
                if (index >= ports.size()) {
                    at.fail("Too many positional tensor operands: " + name);
                }
                if (!ports[index].bool_or("variadic", false)) {
                    ++positional;
                }
            } else {
                auto found = std::find_if(ports.begin(), ports.end(),
                                          [&](const Json& p) { return p.at("name").string() == key; });
                if (found == ports.end()) {
                    at.fail("Unknown operator argument: " + name + "." + key);
                }
                index = static_cast<size_t>(found - ports.begin());
            }
            if (!args[i].tensor() && args[i].constant.is_null() &&
                ports[index].contains("default") && ports[index].at("default").is_null()) {
                if (operands.count(index) || !explicit_none.insert(index).second) {
                    at.fail("Duplicate tensor operand");
                }
                continue;
            }
            if (!args[i].tensor()) {
                at.fail("Tensor operand required: " + name);
            }
            if (explicit_none.count(index) ||
                (operands.count(index) && (!ports[index].bool_or("variadic", false) || !key.empty()))) {
                at.fail("Duplicate tensor operand");
            }
            if (!ports[index].bool_or("variadic", false) && args[i].tensors.size() != 1) {
                at.fail("Expected single tensor operand");
            }
            std::vector<std::string>& values = operands[index];
            values.insert(values.end(), args[i].tensors.begin(), args[i].tensors.end());
        }
        std::vector<std::string> inputs;
        bool omitted = false;
        for (size_t i = 0; i < ports.size(); ++i) {
            auto found = operands.find(i);
            if (found == operands.end()) {
                if (!ports[i].contains("default"))
                    at.fail("Missing tensor operand: " + ports[i].at("name").string());
                omitted = true;
            } else {
                if (omitted)
                    at.fail("Optional tensor operands may only be omitted at the end");
                inputs.insert(inputs.end(), found->second.begin(), found->second.end());
            }
        }
        const auto& outputs = spec.at("outputs").array();
        size_t count = outputs.size();
        if (!outputs.empty() && outputs.back().bool_or("variadic", false)) {
            if (!expected)
                at.fail("Variadic results require explicit tuple assignment");
            count = expected;
        }
        return emit(name, inputs, attributes, count, hint, at);
    }

    Value call(Module& owner, const Function& function, const Expr& expr, const std::vector<Value>& values,
               const std::string& hint, size_t expected) {
        const auto identity = owner.path + "::" + function.name;
        if (function.name == "main" || std::find(stack_.begin(), stack_.end(), identity) != stack_.end())
            expr.location.fail("Recursive function call: " + function.name);
        if (stack_.size() >= 32)
            expr.location.fail("Function nesting limit exceeded");
        ModuleScope scope(current_module_, &owner);
        Environment local = owner.globals;
        std::set<std::string> supplied;
        size_t positional = 0;
        for (size_t i = 0; i < values.size(); ++i) {
            size_t index = positional++;
            if (!expr.keys[i].empty()) {
                auto found = std::find_if(function.arguments.begin(), function.arguments.end(),
                                          [&](const Argument& a) { return a.name == expr.keys[i]; });
                if (found == function.arguments.end())
                    expr.location.fail("Unknown function argument: " + expr.keys[i]);
                index = static_cast<size_t>(found - function.arguments.begin());
            }
            if (index >= function.arguments.size())
                expr.location.fail("Too many function arguments");
            const auto& arg = function.arguments[index];
            if (arg.keyword && expr.keys[i].empty())
                expr.location.fail("Argument is keyword-only: " + arg.name);
            if (!supplied.insert(arg.name).second)
                expr.location.fail("Duplicate function argument: " + arg.name);
            local[arg.name] = values[i];
        }
        for (const Argument& arg : function.arguments) {
            const bool optional_none = arg.optional && evaluate(arg.fallback, owner.globals).constant.is_null();
            if (!supplied.count(arg.name)) {
                if (!arg.optional) {
                    expr.location.fail("Missing function argument: " + arg.name);
                }
                local[arg.name] = evaluate(arg.fallback, local);
            }
            const Value& current_val = local.at(arg.name);
            if (optional_none && !current_val.tensor() && current_val.constant.is_null()) {
                continue;
            }
            if (!arg.type.kind.empty()) {
                check_type(arg, current_val, local);
            } else if (!current_val.tensor()) {
                arg.location.fail("Configuration parameters require explicit types");
            }
        }
        stack_.push_back(identity);
        const auto prefix = unique(hint.empty() ? function.name : hint) + "__";
        auto result =
            statements(function.body, local, prefix, function.results.empty() ? expected : function.results.size());
        stack_.pop_back();
        if (!function.results.empty()) {
            if (result.tensors.size() != function.results.size())
                expr.location.fail("Function return count mismatch");
            for (size_t i = 0; i < function.results.size(); ++i)
                check_type(function.results[i], Value{Json{}, {result.tensors[i]}}, local);
        }
        return result;
    }

    void check_type(const Argument& arg, const Value& value, Environment& env) {
        try {
            check_type_impl(arg, value, env);
        } catch (const syntax::Error&) {
            throw;
        } catch (const std::exception& error) {
            arg.location.fail(error.what());
        }
    }
    void check_type_impl(const Argument& arg, const Value& value, Environment& env) {
        if (arg.type.text == "Tensor") {
            value.single(arg.location);
            if (arg.type.kind == "call") {
                auto port = port_type(arg, env);
                Node contract;
                contract.name = unique("contract");
                contract.operation = "__contract";
                contract.inputs = value.tensors;
                Json::Array shape, maximum;
                for (int dim : port.shape)
                    shape.push_back(dim);
                for (int dim : port.max_shape)
                    maximum.push_back(dim);
                contract.attributes =
                    Json::Object{{"shape", shape},
                                 {"max_shape", maximum},
                                 {"dtype", dtype_name(port.dtype)},
                                 {"location", arg.location.file + ":" + std::to_string(arg.location.line)}};
                program_.nodes.push_back(std::move(contract));
            }
        } else {
            if (value.tensor())
                arg.location.fail("Expected scalar configuration argument");
            if (arg.type.kind != "name")
                arg.location.fail("Expected a scalar type name");
            if (arg.type.text == "int")
                value.constant.integer();
            else if (arg.type.text == "float")
                value.constant.number();
            else if (arg.type.text == "bool")
                value.constant.boolean();
            else if (arg.type.text == "str")
                value.constant.string();
            else if (arg.type.text == "array")
                value.constant.array();
            else
                arg.location.fail("Unknown argument type: " + arg.type.text);
        }
    }
    Port port_type(const Argument& arg, Environment& env) {
        try {
            return port_type_impl(arg, env);
        } catch (const syntax::Error&) {
            throw;
        } catch (const std::exception& error) {
            arg.location.fail(error.what());
        }
    }
    Port port_type_impl(const Argument& arg, Environment& env) {
        const auto& type = arg.type;
        if (type.kind != "call" || type.text != "Tensor" || type.args.empty())
            arg.location.fail("Expected Tensor([dimensions], dtype = ...) annotation");
        if (!type.keys[0].empty())
            arg.location.fail("Tensor shape must be positional");
        Port port;
        port.name = arg.name;
        auto dimensions = [&](const Expr& expr) {
            auto value = evaluate(expr, env);
            if (value.tensor())
                expr.location.fail("Shape must be constant");
            Shape shape;
            for (const auto& dim : value.constant.array()) {
                const int size = dim.integer();
                if (size == 0 || size < -1)
                    expr.location.fail("Dimensions must be positive or -1");
                shape.push_back(size);
            }
            if (shape.size() > 8)
                expr.location.fail("Tensor rank exceeds eight");
            return shape;
        };
        port.shape = dimensions(type.args[0]);
        std::set<std::string> seen;
        for (size_t i = 1; i < type.args.size(); ++i) {
            const auto& key = type.keys[i];
            if (!seen.insert(key).second)
                arg.location.fail("Duplicate Tensor attribute: " + key);
            if (key == "dtype")
                port.dtype = parse_dtype(evaluate(type.args[i], env).constant.string());
            else if (key == "max_shape")
                port.max_shape = dimensions(type.args[i]);
            else
                arg.location.fail("Unknown Tensor attribute: " + key);
        }
        if (seen.count("max_shape")) {
            if (port.max_shape.size() != port.shape.size())
                arg.location.fail("max_shape rank mismatch");
            for (size_t i = 0; i < port.shape.size(); ++i)
                if (port.shape[i] > 0 && port.max_shape[i] > 0 && port.shape[i] > port.max_shape[i])
                    arg.location.fail("Static dimension exceeds max_shape");
        }
        return port;
    }

    Value statements(const std::vector<Statement>& body, Environment& env, const std::string& prefix, size_t expected,
                     bool loop = false, std::set<std::string> constants = {}) {
        for (size_t index = 0; index < body.size(); ++index) {
            const auto& statement = body[index];
            const auto& at = statement.location;
            if (++expanded_statements_ > 200000)
                at.fail("Expanded statement limit exceeded");
            if (statement.kind == "assert") {
                assertion(statement, env);
                continue;
            }
            if (statement.kind == "return") {
                if (loop)
                    at.fail("Return inside a compile-time loop is not supported");
                if (index + 1 != body.size())
                    at.fail("Unreachable statement after return");
                auto result = evaluate(statement.expression, env, prefix + "return", expected);
                if (!result.tensor())
                    at.fail("Functions must return tensors");
                return result;
            }
            if (statement.kind == "for") {
                const auto& range = statement.expression;
                if (range.kind != "call" || range.text != "range" || range.args.empty() || range.args.size() > 2)
                    at.fail("Loop requires range(stop) or range(start, stop)");
                for (const auto& key : range.keys)
                    if (!key.empty())
                        at.fail("range arguments must be positional");
                const int start = range.args.size() == 1 ? 0 : evaluate(range.args[0], env).constant.integer();
                const int end = evaluate(range.args.back(), env).constant.integer();
                if (end < start || static_cast<int64_t>(end) - start > 10000)
                    at.fail("Invalid loop range (limit 10000 iterations)");
                const auto name = statement.names[0];
                if (env.count(name) || current_module_->imports.count(name))
                    at.fail("Loop index shadows an existing name: " + name);
                const auto before = env;
                auto loop_constants = constants;
                loop_constants.insert(name);
                for (int i = start; i < end; ++i) {
                    env[name] = Value{Json(i)};
                    statements(statement.body, env, prefix + name + std::to_string(i) + "__", 0, true, loop_constants);
                    for (auto it = env.begin(); it != env.end();) {
                        if (!before.count(it->first))
                            it = env.erase(it);
                        else
                            ++it;
                    }
                }
                continue;
            }
            auto value = evaluate(statement.expression, env, prefix + statement.names[0], statement.names.size());
            if (statement.kind == "const" && value.tensor())
                at.fail("const requires a compile-time value");
            if (statement.kind == "const" && !statement.type.kind.empty()) {
                Argument declaration;
                declaration.location = at;
                declaration.type = statement.type;
                check_type(declaration, value, env);
            }
            if (statement.names.size() > 1 && value.tensors.size() != statement.names.size())
                at.fail("Tuple assignment count mismatch");
            std::set<std::string> assigned;
            for (size_t i = 0; i < statement.names.size(); ++i) {
                const auto& name = statement.names[i];
                if (!assigned.insert(name).second)
                    at.fail("Duplicate assignment target: " + name);
                if (constants.count(name) || current_module_->globals.count(name) ||
                    current_module_->imports.count(name))
                    at.fail("Cannot reassign constant: " + name);
                if (statement.kind == "const") {
                    if (env.count(name))
                        at.fail("Constant shadows an existing local: " + name);
                    constants.insert(name);
                }
                env[name] = statement.names.size() == 1 ? value : Value{Json{}, {value.tensors[i]}};
            }
        }
        if (!loop) {
            if (!body.empty())
                body.back().location.fail("Function must end with return");
            throw std::invalid_argument("Empty function body");
        }
        return {};
    }

    Program program_;
    Environment builtin_values_;
    std::map<std::string, Module> modules_;
    Module* current_module_ = nullptr;
    std::map<std::string, size_t> names_;
    std::vector<std::string> import_stack_, stack_;
    size_t expanded_statements_ = 0;
    int evaluation_depth_ = 0;
};
} // namespace

Program compile(const Json& source_bundle) {
    return Compiler().run(source_bundle);
}

Json parse_catalog(const std::string& source) {
    const auto unit = syntax::parse(source, "Kernals.graph");
    Compiler constants;
    Json::Object entries;
    for (const auto& function : unit.functions) {
        if (!function.external)
            function.location.fail("Catalog requires extern functions");
        Json::Array inputs, outputs;
        Json::Object config;
        for (const auto& arg : function.arguments) {
            if (arg.type.text == "Tensor") {
                Json::Object port{{"name", arg.name}};
                if (!arg.type.args.empty())
                    port["shape"] = constants.constant(arg.type.args[0]);
                if (arg.optional)
                    port["default"] = constants.constant(arg.fallback);
                if (arg.variadic)
                    port["variadic"] = true;
                inputs.push_back(port);
            } else {
                const std::map<std::string, std::string> types{{"int", "integer"},
                                                               {"float", "number"},
                                                               {"bool", "boolean"},
                                                               {"str", "string"},
                                                               {"array", "array"}};
                const auto type = types.find(arg.type.text);
                if (type == types.end())
                    arg.location.fail("Unknown catalog argument type");
                Json::Object field{{"type", type->second}};
                if (!arg.type.args.empty())
                    field["enum"] = constants.constant(arg.type.args[0]);
                if (arg.optional) {
                    if (arg.fallback.kind == "name" && arg.fallback.text == "auto")
                        field["default_expression"] = "native";
                    else
                        field["default"] = constants.constant(arg.fallback);
                }
                config[arg.name] = field;
            }
        }
        for (const auto& arg : function.results) {
            Json::Object port{{"name", arg.name}};
            if (!arg.type.args.empty())
                port["shape"] = constants.constant(arg.type.args[0]);
            if (arg.variadic)
                port["variadic"] = true;
            outputs.push_back(port);
        }
        auto name = function.name;
        for (size_t pos = 0; (pos = name.find('.', pos)) != std::string::npos; pos += 2)
            name.replace(pos, 1, "::");
        if (!entries.emplace(name, Json::Object{{"inputs", inputs}, {"outputs", outputs}, {"config", config}}).second)
            function.location.fail("Duplicate exported function");
    }
    return Json::Object{{"entries", entries}};
}
} // namespace elman::language
