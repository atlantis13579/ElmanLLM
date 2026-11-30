#pragma once

#include "IO/Json.h"
#include <memory>
#include <stdexcept>

namespace elman::language::syntax {
class Error : public std::invalid_argument {
  public:
    using std::invalid_argument::invalid_argument;
};
struct Location {
    std::string file;
    size_t line = 1, column = 1;
    [[noreturn]] void fail(const std::string& message) const;
};
struct Expr {
    Location location;
    std::string kind, text;
    Json literal;
    std::vector<Expr> args;
    std::vector<std::string> keys;
};
struct Argument {
    Location location;
    std::string name;
    Expr type, fallback;
    bool optional = false, variadic = false, keyword = false;
};
struct Statement {
    Location location;
    std::string kind;
    std::vector<std::string> names;
    Expr expression, type;
    std::vector<Statement> body;
};
struct Function {
    Location location;
    std::string name;
    bool external = false;
    std::vector<Argument> arguments, results;
    std::vector<Statement> body;
};
struct Import {
    Location location;
    std::string path, alias;
};
struct Unit {
    std::vector<Import> imports;
    std::vector<Statement> initializers;
    std::vector<Function> functions;
    Expr metadata;
};
Unit parse(const std::string& source, const std::string& filename);
} // namespace elman::language::syntax
