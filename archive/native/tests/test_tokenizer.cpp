// SPDX-License-Identifier: MIT
#include "ps5_native/tokenizer.hpp"
#include <cstdio>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("expected fixture path");
        const auto tokenizer = ps5_native::Tokenizer::load(argv[1]);
        const auto abc = tokenizer.encode("abc");
        if (abc.size() != 1 || abc[0] != 4) throw std::runtime_error("abc did not merge to token 4");
        if (tokenizer.decode(abc.data(), abc.size()) != "abc") throw std::runtime_error("abc round trip differs");
        const auto cab = tokenizer.encode("cab");
        if (cab.size() != 2 || cab[0] != 2 || cab[1] != 3) throw std::runtime_error("cab split differs");
        if (tokenizer.decode(cab.data(), cab.size()) != "cab") throw std::runtime_error("cab round trip differs");
        const auto special = tokenizer.encode("<|im_start|>", true);
        if (special.size() != 1 || special[0] != 5) throw std::runtime_error("control token not matched");
        const auto text = tokenizer.encode(" abc", true);
        if (text.empty() || tokenizer.decode(text.data(), text.size(), false) != " abc")
            throw std::runtime_error("text round trip differs");
        if (tokenizer.decode(&special[0], 1, true) != "") throw std::runtime_error("special token was not skipped");
        if (tokenizer.eos_token() != 5) throw std::runtime_error("U64 EOS metadata was misread");
        std::printf("{\"status\":\"ok\",\"vocab\":%zu,\"abc\":%d,\"cab\":%zu,\"hello\":%zu}\n",
                    tokenizer.vocabulary(), abc[0], cab.size(), text.size());
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"status\":\"error\",\"error\":\"%s\"}\n", error.what());
        return 1;
    }
}
