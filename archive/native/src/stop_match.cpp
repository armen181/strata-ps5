// SPDX-License-Identifier: MIT
#include "ps5_native/stop_match.hpp"

namespace ps5_native {

StopMatch find_stop(const std::string& text, const std::vector<std::string>& stops) {
    StopMatch best;
    if (text.empty()) return best;
    for (size_t index = 0; index < stops.size(); ++index) {
        const std::string& stop = stops[index];
        if (stop.empty() || stop.size() > text.size()) continue;
        const size_t at = text.find(stop);
        if (at == std::string::npos) continue;
        if (!best.found || at < best.at || (at == best.at && stop.size() > best.length)) {
            best.at = at;
            best.length = stop.size();
            best.index = index;
            best.found = true;
        }
    }
    return best;
}

} // namespace ps5_native
