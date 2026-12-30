#include "Text/HuggingFaceTokenizer.h"
#include <stdexcept>

namespace elman {
namespace {
const char* supported_template =
#include "Text/DeepSeekChatTemplate.inc"
;
const char* assistant = u8"<\uff5cAssistant\uff5c>";
const char* eos = u8"<\uff5cend\u2581of\u2581sentence\uff5c>";
const char* outputs_end = u8"<\uff5ctool\u2581outputs\u2581end\uff5c>";

struct ChatSegment {
    std::string text;
    bool structural;
};

std::vector<ChatSegment> build_deepseek_segments(const std::string& bos_token,
                                                 const Json::Array& messages,
                                                 bool generation) {
    if (messages.empty()) {
        throw std::invalid_argument("Chat requires at least one message");
    }
    std::string system;
    for (const Json& message : messages) {
        std::string role = message.at("role").string();
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            throw std::invalid_argument("Unsupported chat role: " + role);
        }
        if (role == "system") {
            system = message.at("content").string();
        }
    }
    std::vector<ChatSegment> segments;
    segments.push_back({bos_token, true});
    if (!system.empty()) {
        segments.push_back({system, false});
    }
    bool is_first = false;
    bool is_tool = false;
    bool is_output_first = true;
    for (const Json& message : messages) {
        std::string role = message.at("role").string();
        const Json& content = message.at("content");
        if (role == "user") {
            is_tool = false;
            segments.push_back({u8"<\uff5cUser\uff5c>", true});
            segments.push_back({content.string(), false});
        } else if (role == "assistant" && content.is_null()) {
            is_tool = false;
            for (const Json& tool : message.at("tool_calls").array()) {
                const Json& function = tool.at("function");
                const bool first = !is_first;
                if (first) {
                    segments.push_back({std::string(assistant) + u8"<\uff5ctool\u2581calls\u2581begin\uff5c>", true});
                } else {
                    segments.push_back({"\n", false});
                }
                segments.push_back({u8"<\uff5ctool\u2581call\u2581begin\uff5c>", true});
                segments.push_back({tool.at("type").string(), false});
                segments.push_back({u8"<\uff5ctool\u2581sep\uff5c>", true});
                segments.push_back({function.at("name").string() + "\n```json\n" +
                                    function.at("arguments").string() + "\n```", false});
                segments.push_back({u8"<\uff5ctool\u2581call\u2581end\uff5c>", true});
                // Preserve the pinned template's global first-call state and delimiters.
                if (first) {
                    is_first = true;
                } else {
                    segments.push_back({std::string(u8"<\uff5ctool\u2581calls\u2581end\uff5c>") + eos, true});
                }
            }
        } else if (role == "assistant") {
            std::string text = content.string();
            if (is_tool) {
                segments.push_back({outputs_end, true});
                segments.push_back({text, false});
                segments.push_back({eos, true});
                is_tool = false;
            } else {
                const size_t end = text.rfind("</think>");
                if (end != std::string::npos) {
                    text.erase(0, end + 8);
                }
                segments.push_back({assistant, true});
                segments.push_back({text, false});
                segments.push_back({eos, true});
            }
        } else if (role == "tool") {
            is_tool = true;
            if (is_output_first) {
                segments.push_back({u8"<\uff5ctool\u2581outputs\u2581begin\uff5c>", true});
                is_output_first = false;
            } else {
                segments.push_back({"\n", false});
            }
            segments.push_back({u8"<\uff5ctool\u2581output\u2581begin\uff5c>", true});
            segments.push_back({content.string(), false});
            segments.push_back({u8"<\uff5ctool\u2581output\u2581end\uff5c>", true});
        }
    }
    if (is_tool) {
        segments.push_back({outputs_end, true});
    }
    if (generation && !is_tool) {
        segments.push_back({std::string(assistant) + "<think>\n", true});
    }
    return segments;
}
}

std::string HuggingFaceTokenizer::render_chatml_chat(const Json::Array& messages, bool generation) const {
    if (messages.empty()) {
        throw std::invalid_argument("Chat requires at least one message");
    }
    std::string result;
    bool has_system = false;
    for (size_t i = 0; i < messages.size(); ++i) {
        const std::string role = messages[i].at("role").string();
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            throw std::invalid_argument("Unsupported ChatML role: " + role);
        }
        if (role == "system") {
            if (i != 0) {
                throw std::invalid_argument("System message must be first");
            }
            has_system = true;
        }
    }
    if (!has_system && chat_template_.find("You are Qwen") != std::string::npos) {
        result += "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n";
    }
    for (const Json& message : messages) {
        const std::string role = message.at("role").string();
        const std::string text = message.at("content").is_null() ? std::string{} : message.at("content").string();
        result += "<|im_start|>" + role + "\n" + text + "<|im_end|>\n";
    }
    if (generation) {
        result += "<|im_start|>assistant\n";
    }
    return result;
}

std::vector<int32_t> HuggingFaceTokenizer::encode_chatml_chat(const Json::Array& messages, bool generation) const {
    if (messages.empty()) {
        throw std::invalid_argument("Chat requires at least one message");
    }
    bool has_system = false;
    for (size_t i = 0; i < messages.size(); ++i) {
        const std::string role = messages[i].at("role").string();
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            throw std::invalid_argument("Unsupported ChatML role: " + role);
        }
        if (role == "system") {
            if (i != 0) {
                throw std::invalid_argument("System message must be first");
            }
            has_system = true;
        }
    }
    std::vector<int32_t> ids;
    if (!has_system && chat_template_.find("You are Qwen") != std::string::npos) {
        encode_template_piece("<|im_start|>", ids);
        ordinary("system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.", ids);
        encode_template_piece("<|im_end|>", ids);
        ordinary("\n", ids);
    }
    for (const Json& message : messages) {
        const std::string role = message.at("role").string();
        const std::string text = message.at("content").is_null() ? std::string{} : message.at("content").string();
        encode_template_piece("<|im_start|>", ids);
        ordinary(role + "\n" + text, ids);
        encode_template_piece("<|im_end|>", ids);
        ordinary("\n", ids);
    }
    if (generation) {
        encode_template_piece("<|im_start|>", ids);
        ordinary("assistant\n", ids);
    }
    return ids;
}

std::string HuggingFaceTokenizer::render_chat(const Json::Array& messages, bool generation) const {
    if (qwen35_chat_) {
        return render_qwen35_chat(messages, generation);
    }
    if (chatml_chat_) {
        return render_chatml_chat(messages, generation);
    }
    if (chat_template_ != supported_template) {
        throw std::invalid_argument("Unsupported chat template; expected pinned DeepSeek-R1-Distill-Qwen template");
    }
    const std::vector<ChatSegment> segments = build_deepseek_segments(bos_token_, messages, generation);
    std::string result;
    for (const ChatSegment& segment : segments) {
        result += segment.text;
    }
    return result;
}

std::vector<int32_t> HuggingFaceTokenizer::encode_chat(const Json::Array& messages, bool generation) const {
    // Tokenize untrusted message payloads with ordinary() so user text cannot
    // forge special role/turn/EOS control tokens.
    if (qwen35_chat_) {
        return encode_qwen35_chat(messages, generation);
    }
    if (chatml_chat_) {
        return encode_chatml_chat(messages, generation);
    }
    if (chat_template_ != supported_template) {
        throw std::invalid_argument("Unsupported chat template; expected pinned DeepSeek-R1-Distill-Qwen template");
    }
    const std::vector<ChatSegment> segments = build_deepseek_segments(bos_token_, messages, generation);
    std::vector<int32_t> ids;
    std::string plain_buffer;
    for (const ChatSegment& segment : segments) {
        if (segment.structural) {
            if (!plain_buffer.empty()) {
                ordinary(plain_buffer, ids);
                plain_buffer.clear();
            }
            encode_template_piece(segment.text, ids);
        } else {
            plain_buffer += segment.text;
        }
    }
    if (!plain_buffer.empty()) {
        ordinary(plain_buffer, ids);
    }
    return ids;
}
} // namespace elman
