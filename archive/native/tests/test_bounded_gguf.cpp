// SPDX-License-Identifier: MIT
// Exercise actual sparse-file reads beyond 4 GiB with only a 4 KiB header view.
#include "strata/artifact/gguf_reader.hpp"
#include <functional>
#include <iostream>

namespace {
void require(bool condition, const char* message) { if (!condition) throw std::runtime_error(message); }
void refused(const std::function<void()>& call) {
    try { call(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid read/view was accepted");
}
struct Fixture {
    char name[64] = "/tmp/strata-native-bounded-XXXXXX";
    int fd = mkstemp(name);
    Fixture() { require(fd >= 0,"fixture create failed"); }
    ~Fixture() { if (fd >= 0) ::close(fd); unlink(name); }
};
void append(std::vector<uint8_t>& data, uint64_t value, unsigned bytes) {
    for (unsigned i=0; i<bytes; ++i) data.push_back(uint8_t(value >> (8*i)));
}
void string(std::vector<uint8_t>& data, const std::string& s) {
    append(data,s.size(),8); data.insert(data.end(),s.begin(),s.end());
}
}
int main() {
    try {
        Fixture fixture;
        constexpr uint64_t offset = UINT64_C(5) << 30;
        std::vector<uint8_t> header;
        append(header,0x46554747,4); append(header,3,4); append(header,1,8); append(header,1,8);
        string(header,"general.architecture"); append(header,8,4); string(header,"qwen4exp");
        string(header,"probe.weight"); append(header,1,4); append(header,256,8); append(header,17,4); append(header,offset,8);
        while (header.size()%32) header.push_back(0);
        require(pwrite(fixture.fd,header.data(),header.size(),0) == ssize_t(header.size()),"header write failed");
        require(ftruncate(fixture.fd,off_t(header.size()+offset+74)) == 0,"sparse truncate failed");
        const uint8_t first = 41, last = 217;
        require(pwrite(fixture.fd,&first,1,off_t(header.size()+offset)) == 1,"first byte write failed");
        require(pwrite(fixture.fd,&last,1,off_t(header.size()+offset+73)) == 1,"last byte write failed");
        strata::GgufFile index(fixture.name,4096);
        require(index.mapped_bytes() == 4096,"mapping was not bounded");
        require(index.file_size() == header.size()+offset+74,"real file size lost");
        const auto* tensor = index.find("probe.weight"); require(tensor,"tensor missing");
        uint8_t byte=0;
        index.read_tensor_bytes(*tensor,0,&byte,1); require(byte==first,"high-offset first byte mismatch");
        index.read_tensor_bytes(*tensor,73,&byte,1); require(byte==last,"high-offset last byte mismatch");
        refused([&]{ index.tensor_data(*tensor); });
        refused([&]{ index.read_tensor_bytes(*tensor,74,&byte,1); });
        refused([&]{ index.read_tensor_bytes(*tensor,UINT64_MAX,&byte,1); });
        refused([&]{ index.read_tensor_bytes(*tensor,0,nullptr,1); });
        index.read_tensor_bytes(*tensor,74,nullptr,0); // a zero-byte read at the endpoint is valid
        refused([&]{ strata::GgufFile too_small(fixture.name,32); });
        require(ftruncate(fixture.fd,4096) == 0,"truncate for short-read test failed");
        refused([&]{ index.read_tensor_bytes(*tensor,0,&byte,1); });
        uint8_t malformed[8]; std::memset(malformed,255,sizeof(malformed));
        refused([&]{ strata::Cursor cursor(malformed,sizeof(malformed)); cursor.str(); });
        std::cout << "bounded GGUF: high-offset reads, view bounds, header cap, short reads and corrupt length passed\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
