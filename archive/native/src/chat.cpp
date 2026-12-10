// SPDX-License-Identifier: MIT
#include "ps5_native/chat.hpp"

#include <stdexcept>

namespace ps5_native {
namespace {
std::string trim(const std::string& text) {
    size_t first = 0, last = text.size();
    while (first < last && (text[first] == ' ' || text[first] == '\t' || text[first] == '\n' ||
                            text[first] == '\r' || text[first] == '\f' || text[first] == '\v'))
        ++first;
    while (last > first && (text[last - 1] == ' ' || text[last - 1] == '\t' || text[last - 1] == '\n' ||
                            text[last - 1] == '\r' || text[last - 1] == '\f' || text[last - 1] == '\v'))
        --last;
    return text.substr(first, last - first);
}

std::string reasoning_instructions(const ChatOptions& options) {
    if (!options.enable_thinking) return {};
    std::string effort = options.reasoning_effort.empty() ? "xhigh" : options.reasoning_effort;
    if (effort == "high") effort = "xhigh";
    if (effort == "xhigh")
        return "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
               "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
               "clarity in the final answer.";
    if (effort == "low")
        return "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
               "conclusion without unnecessary elaboration.";
    if (effort == "medium") return {};
    throw RequestError("unsupported reasoning_effort: " + effort);
}
} // namespace

std::string format_chatml(const std::vector<ChatMessage>& messages, const ChatOptions& options) {
    if (messages.empty()) throw RequestError("no chat messages");

    size_t first = 0;
    std::string system;
    while (first < messages.size() &&
           (messages[first].role == "system" || messages[first].role == "developer")) {
        const std::string part = trim(messages[first].content);
        if (!part.empty()) {
            if (!system.empty()) system.push_back('\n');
            system += part;
        }
        ++first;
    }

    const std::string reasoning = reasoning_instructions(options);
    std::string prompt;
    if (!system.empty()) {
        prompt += "<|im_start|>system\n";
        if (!reasoning.empty()) {
            prompt += reasoning;
            prompt += "\n\n";
        }
        prompt += system;
        prompt += "<|im_end|>\n";
    } else if (!reasoning.empty()) {
        prompt += "<|im_start|>system\n";
        prompt += reasoning;
        prompt += "<|im_end|>\n";
    }

    for (size_t i = first; i < messages.size(); ++i) {
        const ChatMessage& message = messages[i];
        if (message.role == "user" || message.role == "assistant") {
            prompt += "<|im_start|>";
            prompt += message.role;
            prompt.push_back('\n');
            prompt += message.content;
            prompt += "<|im_end|>\n";
            continue;
        }
        if (message.role == "tool") {
            const bool starts = i == first || messages[i - 1].role != "tool";
            const bool ends = i + 1 == messages.size() || messages[i + 1].role != "tool";
            if (starts) prompt += "<|im_start|>user";
            prompt += "\n<tool_response>\n";
            prompt += message.content;
            prompt += "\n</tool_response>";
            if (ends) prompt += "<|im_end|>\n";
            continue;
        }
        throw RequestError("unsupported chat role: " + message.role);
    }

    if (options.add_generation_prompt) {
        prompt += "<|im_start|>assistant\n";
        if (options.enable_thinking) {
            prompt += "<think>\n";
        } else {
            prompt += "<think>\n\n</think>\n\n";
        }
    }
    return prompt;
}

} // namespace ps5_native
