// SPDX-License-Identifier: MIT
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

namespace ps5_native {

struct ChatMessage {
    std::string role;
    std::string content;
};

struct RequestError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ChatOptions {
    // The stored template defaults to thinking when the token is undefined.
    // The server chooses its own default; the renderer honours the explicit
    // value it receives.
    bool enable_thinking = false;
    std::string reasoning_effort = "xhigh";
    bool add_generation_prompt = true;
};

// The supported text-chat subset of the model's stored Jinja template:
// merged leading system/developer messages, user/assistant turns, grouped
// tool-response messages, reasoning instructions, the <think> special token
// and the exact assistant suffix. Unsupported roles and tool calls throw
// rather than rendering a different conversation.
std::string format_chatml(const std::vector<ChatMessage>& messages, const ChatOptions& options);

} // namespace ps5_native
