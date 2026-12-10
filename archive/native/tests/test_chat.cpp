// SPDX-License-Identifier: MIT
#include "ps5_native/chat.hpp"
#include <cstdio>
#include <stdexcept>
int main() {
    try {
        const std::string xhigh =
            "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
            "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
            "clarity in the final answer.";
        std::vector<ps5_native::ChatMessage> messages{{"user", "hi"}};
        ps5_native::ChatOptions off;
        off.enable_thinking = false;
        const std::string expected_off =
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        if (ps5_native::format_chatml(messages, off) != expected_off)
            throw std::runtime_error("thinking-off template differs");
        ps5_native::ChatOptions on;
        on.enable_thinking = true;
        const std::string expected_on =
            "<|im_start|>system\n" + xhigh + "<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n" +
            "<|im_start|>assistant\n<think>\n";
        if (ps5_native::format_chatml(messages, on) != expected_on)
            throw std::runtime_error("thinking-on template differs");
        std::vector<ps5_native::ChatMessage> merged{
            {"system", " first "}, {"developer", "second"}, {"user", "hi"}, {"assistant", "hello"},
            {"user", "again"}};
        const std::string merged_expected =
            "<|im_start|>system\nfirst\nsecond<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>assistant\nhello<|im_end|>\n<|im_start|>user\nagain<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        if (ps5_native::format_chatml(merged, off) != merged_expected)
            throw std::runtime_error("merged system/history template differs");
        bool refused = false;
        try { ps5_native::format_chatml({{"tool_call", "x"}}, off); }
        catch (const std::runtime_error&) { refused = true; }
        if (!refused) throw std::runtime_error("unsupported role accepted");
        std::printf("{\"status\":\"ok\",\"thinking_off\":%zu,\"thinking_on\":%zu,\"merged\":%zu}\n",
                    expected_off.size(), expected_on.size(), merged_expected.size());
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"status\":\"error\",\"error\":\"%s\"}\n", error.what());
        return 1;
    }
}
