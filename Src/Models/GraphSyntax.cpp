#include "Models/GraphSyntax.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace elman::language::syntax {
[[noreturn]] void Location::fail(const std::string& message) const {
    throw Error(file + ":" + std::to_string(line) + ":" + std::to_string(column) + ": " + message);
}
namespace {
struct Token {
    Location location;
    std::string kind, text;
};
std::vector<Token> tokenize(const std::string& source, const std::string& file) {
    std::vector<Token> tokens;
    Location at{file};
    size_t offset = 0;
    auto advance = [&] {
        if (source[offset++] == '\n') {
            ++at.line;
            at.column = 1;
        } else
            ++at.column;
    };
    while (offset < source.size()) {
        const auto c = static_cast<unsigned char>(source[offset]);
        if (std::isspace(c)) {
            advance();
            continue;
        }
        if (c == '#' || (c == '/' && offset + 1 < source.size() && source[offset + 1] == '/')) {
            while (offset < source.size() && source[offset] != '\n')
                advance();
            continue;
        }
        Token token{at};
        const auto start = offset;
        if (std::isalpha(c) || c == '_') {
            token.kind = "identifier";
            do {
                advance();
            } while (offset < source.size() &&
                     (std::isalnum(static_cast<unsigned char>(source[offset])) || source[offset] == '_'));
        } else if (std::isdigit(c)) {
            token.kind = "number";
            while (offset < source.size() && std::isdigit(static_cast<unsigned char>(source[offset])))
                advance();
            if (offset < source.size() && source[offset] == '.') {
                advance();
                while (offset < source.size() && std::isdigit(static_cast<unsigned char>(source[offset])))
                    advance();
            }
            if (offset < source.size() && (source[offset] == 'e' || source[offset] == 'E')) {
                advance();
                if (offset < source.size() && (source[offset] == '+' || source[offset] == '-'))
                    advance();
                while (offset < source.size() && std::isdigit(static_cast<unsigned char>(source[offset])))
                    advance();
            }
        } else if (c == '"') {
            token.kind = "string";
            advance();
            bool closed = false;
            while (offset < source.size()) {
                const auto next = source[offset];
                if (next == '\n' || next == '\r')
                    token.location.fail("Newline in string literal");
                advance();
                if (next == '"') {
                    closed = true;
                    break;
                }
                if (next == '\\' && offset < source.size())
                    advance();
            }
            if (!closed)
                token.location.fail("Unterminated string literal");
        } else {
            token.kind = "symbol";
            if (source.compare(offset, 3, "...") == 0) {
                advance();
                advance();
                advance();
            } else if (source.compare(offset, 2, "->") == 0 || source.compare(offset, 2, "==") == 0 ||
                       source.compare(offset, 2, "!=") == 0 || source.compare(offset, 2, "<=") == 0 ||
                       source.compare(offset, 2, ">=") == 0) {
                advance();
                advance();
            } else if (std::string("(){}[],:;=+-*/@.%<>").find(c) != std::string::npos)
                advance();
            else
                at.fail("Unexpected character");
        }
        token.text = source.substr(start, offset - start);
        tokens.push_back(std::move(token));
        if (tokens.size() > 1000000)
            at.fail("Source token limit exceeded");
    }
    tokens.push_back({at, "eof", "<eof>"});
    return tokens;
}
class Parser {
  public:
    explicit Parser(std::vector<Token> tokens) : tokens_(std::move(tokens)) {}
    Unit run() {
        Unit unit;
        while (peek().kind != "eof") {
            if (take("import")) {
                auto token = peek();
                if (token.kind != "string")
                    token.location.fail("Expected import path string");
                ++index_;
                Import imported{token.location, literal(token).string(), ""};
                if (take("as"))
                    imported.alias = identifier();
                unit.imports.push_back(std::move(imported));
                require(";");
            } else if (take("const")) {
                Statement statement;
                statement.location = peek().location;
                statement.kind = "const";
                statement.names.push_back(identifier());
                if (take(":"))
                    statement.type = expression();
                require("=");
                statement.expression = expression();
                require(";");
                unit.initializers.push_back(std::move(statement));
            } else if (peek().text == "assert") {
                unit.initializers.push_back(assertion());
            } else if (peek().text == "model") {
                if (!unit.metadata.kind.empty())
                    peek().location.fail("Duplicate model declaration");
                unit.metadata = expression();
                if (unit.metadata.kind != "call" || unit.metadata.text != "model")
                    unit.metadata.location.fail("Expected model(...) declaration");
                require(";");
            } else {
                Function function;
                function.location = peek().location;
                function.external = take("extern");
                require("function");
                function.name = identifier();
                if (function.external)
                    while (take("."))
                        function.name += "." + identifier();
                function.arguments = arguments();
                if (take("->")) {
                    if (peek().text == "(")
                        function.results = arguments();
                    else {
                        Argument output;
                        output.location = peek().location;
                        output.name = "output";
                        output.type = expression();
                        function.results.push_back(std::move(output));
                    }
                }
                if (function.external)
                    require(";");
                else
                    function.body = block();
                unit.functions.push_back(std::move(function));
            }
        }
        return unit;
    }

  private:
    Statement assertion() {
        Statement statement;
        statement.location = peek().location;
        statement.kind = "assert";
        statement.expression = expression();
        require(";");
        return statement;
    }
    const Token& peek(size_t ahead = 0) const { return tokens_.at(std::min(index_ + ahead, tokens_.size() - 1)); }
    bool take(const std::string& text) {
        if (peek().text != text)
            return false;
        ++index_;
        return true;
    }
    void require(const std::string& text) {
        if (!take(text))
            peek().location.fail("Expected '" + text + "', got '" + peek().text + "'");
    }
    std::string identifier() {
        if (peek().kind != "identifier")
            peek().location.fail("Expected identifier");
        return tokens_[index_++].text;
    }
    Json literal(const Token& token) {
        try {
            return Json::parse(token.text);
        } catch (const std::exception& error) {
            token.location.fail(error.what());
        }
    }
    std::vector<Argument> arguments() {
        require("(");
        std::vector<Argument> result;
        bool keyword = false;
        if (take(")"))
            return result;
        do {
            if (take("*")) {
                if (keyword)
                    peek().location.fail("Duplicate keyword-only separator");
                keyword = true;
                require(",");
            }
            Argument arg;
            arg.location = peek().location;
            arg.name = identifier();
            arg.keyword = keyword;
            if (take(":"))
                arg.type = expression();
            arg.variadic = take("...");
            if (take("=")) {
                arg.optional = true;
                arg.fallback = expression();
            }
            result.push_back(std::move(arg));
        } while (take(",") && peek().text != ")");
        require(")");
        return result;
    }
    std::vector<Statement> block() {
        if (++depth_ > 128)
            peek().location.fail("Syntax nesting limit exceeded");
        require("{");
        std::vector<Statement> statements;
        while (!take("}")) {
            Statement statement;
            statement.location = peek().location;
            if (peek().text == "assert") {
                statement = assertion();
            } else if (take("for")) {
                statement.kind = "for";
                statement.names.push_back(identifier());
                require("in");
                statement.expression = expression();
                statement.body = block();
            } else {
                if (take("return")) {
                    statement.kind = "return";
                } else {
                    statement.kind = take("const") ? "const" : "assign";
                    const bool parenthesized = take("(");
                    do {
                        statement.names.push_back(identifier());
                    } while (take(","));
                    if (parenthesized)
                        require(")");
                    if (statement.kind == "const") {
                        if (statement.names.size() != 1)
                            statement.location.fail("const declares one name");
                        if (take(":"))
                            statement.type = expression();
                    }
                    require("=");
                }
                statement.expression = expression();
                if (take(",")) {
                    Expr tuple{statement.location, "tuple"};
                    tuple.args.push_back(std::move(statement.expression));
                    do {
                        tuple.args.push_back(expression());
                    } while (take(","));
                    statement.expression = std::move(tuple);
                }
                require(";");
            }
            statements.push_back(std::move(statement));
        }
        --depth_;
        return statements;
    }
    static int precedence(const std::string& op) {
        if (op == "or")
            return 1;
        if (op == "and")
            return 2;
        if (op == "==" || op == "!=" || op == "<" || op == ">" || op == "<=" || op == ">=")
            return 3;
        if (op == "+" || op == "-")
            return 4;
        if (op == "*" || op == "/" || op == "@" || op == "%")
            return 5;
        return 0;
    }
    Expr expression(int minimum = 1) {
        if (++depth_ > 128)
            peek().location.fail("Expression nesting limit exceeded");
        Expr left = atom();
        while (precedence(peek().text) >= minimum) {
            auto op = tokens_[index_++];
            Expr binary{op.location, "binary", op.text};
            binary.args.push_back(std::move(left));
            binary.args.push_back(expression(precedence(op.text) + 1));
            left = std::move(binary);
        }
        --depth_;
        return left;
    }
    Expr atom() {
        auto token = peek();
        if (take("-") || take("+") || take("not")) {
            Expr result{token.location, "unary", token.text};
            result.args.push_back(expression(token.text == "not" ? 3 : 6));
            return result;
        }
        if (take("[")) {
            Expr result{token.location, "array"};
            if (!take("]")) {
                do {
                    result.args.push_back(expression());
                } while (take(",") && peek().text != "]");
                require("]");
            }
            return result;
        }
        if (take("(")) {
            auto first = expression();
            if (take(",")) {
                Expr result{token.location, "tuple"};
                result.args.push_back(std::move(first));
                do {
                    result.args.push_back(expression());
                } while (take(","));
                require(")");
                return result;
            }
            require(")");
            return first;
        }
        if (token.kind == "number" || token.kind == "string") {
            ++index_;
            return {token.location, "literal", "", literal(token)};
        }
        Expr result{token.location, "name", identifier()};
        while (take("."))
            result.text += "." + identifier();
        if (take("(")) {
            result.kind = "call";
            bool keyword = false;
            if (!take(")")) {
                do {
                    std::string key;
                    if (peek().kind == "identifier" && peek(1).text == "=") {
                        key = identifier();
                        require("=");
                        keyword = true;
                    } else if (keyword)
                        peek().location.fail("Positional argument after keyword argument");
                    result.keys.push_back(key);
                    result.args.push_back(expression());
                } while (take(",") && peek().text != ")");
                require(")");
            }
        }
        return result;
    }
    std::vector<Token> tokens_;
    size_t index_ = 0;
    int depth_ = 0;
};
} // namespace
Unit parse(const std::string& source, const std::string& filename) {
    return Parser(tokenize(source, filename)).run();
}
} // namespace elman::language::syntax
