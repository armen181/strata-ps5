// SPDX-License-Identifier: MIT
#include "ps5_native/http_server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <netinet/in.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

namespace ps5_native {
namespace {

struct BadRequest : std::runtime_error {
    using std::runtime_error::runtime_error;
};

bool client_alive(int client) {
    char byte = 0;
    const ssize_t n = recv(client, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return false;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) return true;
    if (n < 0) return false;
    return true;
}

std::string number(double value) {
    char text[48];
    std::snprintf(text, sizeof(text), "%.6f", value);
    return text;
}

std::string number(double value, int precision) {
    char text[48];
    std::snprintf(text, sizeof(text), "%.*f", precision, value);
    return text;
}


struct Json {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool boolean = false;
    double number = 0;
    std::string text;
    std::vector<Json> array;
    std::map<std::string, Json> object;

    const Json* get(const std::string& key) const {
        const auto it = object.find(key);
        return it == object.end() ? nullptr : &it->second;
    }
    const Json& at(const std::string& key) const {
        const Json* value = get(key);
        if (!value) throw BadRequest("missing JSON field: " + key);
        return *value;
    }
    std::string string_or(const std::string& key, const std::string& fallback) const {
        const Json* value = get(key);
        return value && value->type == String ? value->text : fallback;
    }
    double number_or(const std::string& key, double fallback) const {
        const Json* value = get(key);
        return value && value->type == Number ? value->number : fallback;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view text) : text_(text) {}
    Json parse() {
        Json value = parse_value();
        skip();
        if (at_ != text_.size()) throw std::runtime_error("trailing JSON");
        return value;
    }
private:
    void skip() {
        while (at_ < text_.size() && std::isspace((unsigned char)text_[at_])) ++at_;
    }
    char peek() {
        skip();
        if (at_ >= text_.size()) throw std::runtime_error("unexpected end of JSON");
        return text_[at_];
    }
    void expect(char c) {
        if (peek() != c) throw std::runtime_error("unexpected JSON character");
        ++at_;
    }
    Json parse_value() {
        const char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') { Json j; j.type = Json::String; j.text = parse_string(); return j; }
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n') { expect_word("null"); return Json(); }
        return parse_number();
    }
    void expect_word(const char* word) {
        const size_t length = std::strlen(word);
        if (text_.substr(at_, length) != word) throw std::runtime_error("invalid JSON literal");
        at_ += length;
    }
    Json parse_bool() {
        Json j; j.type = Json::Bool;
        if (peek() == 't') { expect_word("true"); j.boolean = true; }
        else { expect_word("false"); j.boolean = false; }
        return j;
    }
    static int hex(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        throw std::runtime_error("invalid JSON escape");
    }
    static void append_utf8(std::string& out, uint32_t c) {
        if (c < 0x80) out.push_back(char(c));
        else if (c < 0x800) { out.push_back(char(0xc0 | (c >> 6))); out.push_back(char(0x80 | (c & 0x3f))); }
        else if (c < 0x10000) {
            out.push_back(char(0xe0 | (c >> 12)));
            out.push_back(char(0x80 | ((c >> 6) & 0x3f)));
            out.push_back(char(0x80 | (c & 0x3f)));
        } else {
            out.push_back(char(0xf0 | (c >> 18)));
            out.push_back(char(0x80 | ((c >> 12) & 0x3f)));
            out.push_back(char(0x80 | ((c >> 6) & 0x3f)));
            out.push_back(char(0x80 | (c & 0x3f)));
        }
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (at_ < text_.size()) {
            const char c = text_[at_++];
            if (c == '"') return out;
            if (c != '\\') { out.push_back(c); continue; }
            if (at_ >= text_.size()) throw std::runtime_error("truncated JSON escape");
            const char e = text_[at_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (at_ + 4 > text_.size()) throw std::runtime_error("truncated JSON unicode");
                    uint32_t code = 0;
                    for (int i = 0; i < 4; ++i) code = code * 16 + hex(text_[at_++]);
                    if (code >= 0xd800 && code <= 0xdbff && at_ + 6 <= text_.size() &&
                        text_[at_] == '\\' && text_[at_ + 1] == 'u') {
                        at_ += 2;
                        uint32_t low = 0;
                        for (int i = 0; i < 4; ++i) low = low * 16 + hex(text_[at_++]);
                        code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                    }
                    append_utf8(out, code);
                    break;
                }
                default: throw std::runtime_error("invalid JSON escape");
            }
        }
        throw std::runtime_error("unterminated JSON string");
    }
    Json parse_number() {
        const char* start = text_.data() + at_;
        char* end = nullptr;
        const double value = std::strtod(start, &end);
        if (end == start) throw std::runtime_error("invalid JSON number");
        at_ += size_t(end - start);
        Json j; j.type = Json::Number; j.number = value;
        return j;
    }
    Json parse_array() {
        expect('[');
        Json j; j.type = Json::Array;
        if (peek() == ']') { ++at_; return j; }
        for (;;) {
            j.array.push_back(parse_value());
            const char c = peek();
            if (c == ']') { ++at_; return j; }
            expect(',');
        }
    }
    Json parse_object() {
        expect('{');
        Json j; j.type = Json::Object;
        if (peek() == '}') { ++at_; return j; }
        for (;;) {
            const std::string key = parse_string();
            expect(':');
            j.object[key] = parse_value();
            const char c = peek();
            if (c == '}') { ++at_; return j; }
            expect(',');
        }
    }
    std::string_view text_;
    size_t at_ = 0;
};

std::string escape(const std::string& value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (unsigned char c : value) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buffer[7];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
                    out += buffer;
                } else {
                    out.push_back(char(c));
                }
        }
    }
    return out;
}

std::string read_request(int client, std::string& method, std::string& path) {
    std::string raw;
    char buffer[4096];
    size_t header_end = std::string::npos;
    while (raw.size() < (1U << 20)) {
        const ssize_t n = recv(client, buffer, sizeof(buffer), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        raw.append(buffer, size_t(n));
        header_end = raw.find("\r\n\r\n");
        if (header_end != std::string::npos) break;
    }
    if (header_end == std::string::npos) throw std::runtime_error("incomplete HTTP request");
    const std::string head = raw.substr(0, header_end);
    const size_t first_space = head.find(' ');
    const size_t second_space = first_space == std::string::npos ? std::string::npos : head.find(' ', first_space + 1);
    if (first_space == std::string::npos || second_space == std::string::npos)
        throw std::runtime_error("invalid HTTP request line");
    method = head.substr(0, first_space);
    path = head.substr(first_space + 1, second_space - first_space - 1);
    const size_t query = path.find('?');
    if (query != std::string::npos) path.resize(query);
    size_t length = 0;
    size_t line_start = head.find("\r\n", second_space);
    line_start = line_start == std::string::npos ? std::string::npos : line_start + 2;
    while (line_start != std::string::npos && line_start < head.size()) {
        size_t line_end = head.find("\r\n", line_start);
        const bool last = line_end == std::string::npos;
        if (last) line_end = head.size();
        const std::string line = head.substr(line_start, line_end - line_start);
        const size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string name = line.substr(0, colon);
            std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            if (name == "content-length") length = size_t(std::strtoull(line.c_str() + colon + 1, nullptr, 10));
        }
        if (last) break;
        line_start = line_end + 2;
    }
    std::string body = raw.substr(header_end + 4);
    while (body.size() < length) {
        const ssize_t n = recv(client, buffer, std::min(sizeof(buffer), length - body.size()), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        body.append(buffer, size_t(n));
    }
    if (body.size() < length) throw std::runtime_error("truncated HTTP body");
    body.resize(length);
    return body;
}

void respond(int client, int status, const std::string& body, const char* type = "application/json") {
    const char* reason = status == 200 ? "OK" : status == 204 ? "No Content" : status == 400 ? "Bad Request"
                       : status == 404 ? "Not Found" : status == 500 ? "Internal Server Error" : "Error";
    std::string text = "HTTP/1.1 " + std::to_string(status) + ' ' + reason + "\r\n";
    text += "Content-Type: "; text += type; text += "\r\n";
    text += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    text += "Access-Control-Allow-Origin: *\r\n";
    text += "Access-Control-Allow-Headers: content-type, authorization\r\n";
    text += "Connection: close\r\n\r\n";
    text += body;
    size_t sent = 0;
    while (sent < text.size()) {
        const ssize_t n = send(client, text.data() + sent, text.size() - sent, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        sent += size_t(n);
    }
}

bool send_all(int client, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = send(client, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        sent += size_t(n);
    }
    return true;
}

// A chunked Server-Sent Events response. The header is sent before generation
// starts so the first token reaches the client as soon as it is sampled; each
// event is one `data: {...}` line and the stream ends with `data: [DONE]`.
struct SseStream {
    int client = -1;
    bool broken = false;

    bool begin() {
        std::string head =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-store\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: content-type, authorization\r\n"
            "Connection: close\r\n\r\n";
        return write_head(head);
    }
    bool event(const std::string& data) {
        if (broken) return false;
        std::string payload = "data: " + data + "\n\n";
        char size[24];
        std::snprintf(size, sizeof(size), "%zx\r\n", payload.size());
        return write_head(std::string(size) + payload + "\r\n");
    }
    void finish() {
        if (broken) return;
        std::string tail = "0\r\n\r\n";
        write_head(tail);
    }
    bool write_head(const std::string& data) {
        if (broken) return false;
        if (!send_all(client, data)) { broken = true; return false; }
        return true;
    }
};

std::vector<ChatMessage> messages_from(const Json& body) {
    const Json& list = body.at("messages");
    if (list.type != Json::Array || list.array.empty()) throw BadRequest("messages must be a nonempty array");
    std::vector<ChatMessage> messages;
    for (const Json& item : list.array) {
        if (item.type != Json::Object) throw BadRequest("message must be an object");
        const Json& role = item.at("role");
        if (role.type != Json::String) throw BadRequest("message role must be a string");
        ChatMessage message;
        message.role = role.text;
        const Json* content = item.get("content");
        if (!content) throw BadRequest("message content is missing");
        if (content->type == Json::String) message.content = content->text;
        else if (content->type == Json::Array) {
            for (const Json& part : content->array) {
                if (part.type == Json::Object && part.get("text")) message.content += part.at("text").text;
            }
        } else throw BadRequest("message content must be a string or text parts");
        messages.push_back(std::move(message));
    }
    return messages;
}

} // namespace

HttpServer::HttpServer(uint16_t port, std::string model_name, Handler handler, std::string build_id,
                       std::string health_fields)
    : port_(port), model_name_(std::move(model_name)), build_id_(std::move(build_id)),
      health_fields_(std::move(health_fields)), handler_(std::move(handler)) {}

void HttpServer::set_live_health(std::function<std::string()> live) {
    std::lock_guard<std::mutex> lock(pending_mutex_);
    live_health_ = std::move(live);
}
void HttpServer::set_health_fields(std::string fields) {
    std::lock_guard<std::mutex> lock(pending_mutex_);
    health_fields_ = std::move(fields);
}

void HttpServer::set_prefix_cache_cap(uint64_t max_bytes) {
    prefix_cache_cap_.store(max_bytes, std::memory_order_relaxed);
}

HttpServer::~HttpServer() { stop(); }

void HttpServer::start() {
    if (listener_ >= 0) throw std::runtime_error("server already started");
    listener_ = socket(AF_INET, SOCK_STREAM, 0);
    if (listener_ < 0) throw std::runtime_error("cannot create HTTP socket");
    int one = 1;
    setsockopt(listener_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    address.sin_port = htons(port_);
    if (bind(listener_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
        close(listener_);
        listener_ = -1;
        throw std::runtime_error("cannot bind HTTP port");
    }
    socklen_t length = sizeof(address);
    getsockname(listener_, reinterpret_cast<sockaddr*>(&address), &length);
    port_ = ntohs(address.sin_port);
    if (listen(listener_, 64) != 0) {
        close(listener_);
        listener_ = -1;
        throw std::runtime_error("cannot listen on HTTP port");
    }
    stopping_ = false;
    generation_ = std::make_unique<GenerationServer>(handler_);
    for (int i = 0; i < 12; ++i) {
        connection_workers_.emplace_back([this] {
            for (;;) {
                int client = -1;
                {
                    std::unique_lock<std::mutex> lock(pending_mutex_);
                    pending_cv_.wait(lock, [&] { return stopping_ || !pending_.empty(); });
                    if (stopping_ && pending_.empty()) return;
                    client = pending_.front();
                    pending_.pop_front();
                }
                struct timeval timeout { 10, 0 };
                setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
                setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
                handle(client);
                close(client);
            }
        });
    }
    thread_ = std::thread([this] { run(); });
}

void HttpServer::stop() {
    if (listener_ < 0 && !generation_) return;
    stopping_ = true;
    if (listener_ >= 0) {
        shutdown(listener_, SHUT_RDWR);
        close(listener_);
        listener_ = -1;
    }
    pending_cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    // Cancel generation before joining connection workers. Otherwise a worker
    // blocked in GenerationJob::wait() keeps shutdown waiting for the whole
    // active generation, including queued work.
    if (generation_) generation_->stop();
    for (auto& worker : connection_workers_) if (worker.joinable()) worker.join();
    connection_workers_.clear();
    {
        std::lock_guard<std::mutex> lock(pending_mutex_);
        for (int client : pending_) close(client);
        pending_.clear();
    }
    generation_.reset();
}

size_t HttpServer::queued() const { return generation_ ? generation_->queued() : 0; }

void HttpServer::run() {
    while (!stopping_) {
        const int client = accept(listener_, nullptr, nullptr);
        if (client < 0) {
            if (errno == EINTR) continue;
            break;
        }
        {
            std::lock_guard<std::mutex> lock(pending_mutex_);
            if (pending_.size() >= 32) {
                respond(client, 503, "{\"error\":{\"message\":\"server busy\"}}");
                close(client);
                continue;
            }
            pending_.push_back(client);
        }
        pending_cv_.notify_one();
    }
}

void HttpServer::handle(int client) {
    try {
        std::string method, path;
        const std::string body = read_request(client, method, path);
        if (method == "OPTIONS") { respond(client, 204, ""); return; }
        if (method == "GET" && path == "/health") {
            std::string fields;
            std::function<std::string()> live;
            {
                std::lock_guard<std::mutex> lock(pending_mutex_);
                fields = health_fields_;
                live = live_health_;
            }
            if (live) {
                const std::string extra = live();
                if (!extra.empty()) fields = fields.empty() ? extra : fields + "," + extra;
            }
            respond(client, 200, "{\"status\":\"ok\",\"model\":\"" + escape(model_name_) +
                                     "\",\"build\":\"" + escape(build_id_) + "\",\"queued\":" +
                                     std::to_string(queued()) + ",\"queued_bytes\":" +
                                     std::to_string(generation_ ? generation_->queued_bytes() : 0) +
                                     ",\"speculation\":{\"kinds\":[\"off\",\"suffix\"" +
                                     (mtp_available_.load() ? std::string(",\"mtp\"") : std::string()) +
                                     "],\"default\":\"off\"}" +
                                     ",\"streaming\":true" +
                                     (fields.empty() ? std::string() : "," + fields) + "}");
            return;
        }
        if (method == "GET" && path == "/v1/models") {
            respond(client, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"" + escape(model_name_) +
                                     "\",\"object\":\"model\",\"created\":0,\"owned_by\":\"strata\"}]}");
            return;
        }
        if (method == "POST" && path == "/v1/chat/completions") {
            const Json request = JsonParser(body).parse();
            auto field_bool = [&](const Json& object, const char* key, bool& value) {
                const Json* item = object.get(key);
                if (!item) return false;
                if (item->type != Json::Bool) throw BadRequest(std::string(key) + " must be a boolean");
                value = item->boolean;
                return true;
            };
            auto field_string = [&](const Json& object, const char* key, std::string& value) {
                const Json* item = object.get(key);
                if (!item) return false;
                if (item->type != Json::String) throw BadRequest(std::string(key) + " must be a string");
                value = item->text;
                return true;
            };

            GenerateOptions options;
            bool stream_response = false;
            if (const Json* stream = request.get("stream")) {
                if (stream->type != Json::Bool) throw BadRequest("stream must be a boolean");
                stream_response = stream->boolean;
            }
            if (const Json* n = request.get("n")) {
                if (n->type != Json::Number || n->number != 1) throw BadRequest("only n=1 is supported");
            }
            if (const Json* tools = request.get("tools"); tools && tools->type == Json::Array && !tools->array.empty())
                throw BadRequest("tools are not supported");
            if (const Json* functions = request.get("functions");
                functions && functions->type == Json::Array && !functions->array.empty())
                throw BadRequest("functions are not supported");
            if (const Json* stop = request.get("stop"); stop && stop->type != Json::Null) {
                if (stop->type == Json::String) {
                    if (stop->text.empty()) throw BadRequest("stop string must not be empty");
                    options.stop.push_back(stop->text);
                } else if (stop->type == Json::Array) {
                    for (const auto& item : stop->array) {
                        if (item.type != Json::String || item.text.empty())
                            throw BadRequest("stop entries must be nonempty strings");
                        options.stop.push_back(item.text);
                    }
                } else {
                    throw BadRequest("stop must be a string or array of strings");
                }
            }
            if (const Json* logprobs = request.get("logprobs"); logprobs && logprobs->type == Json::Bool && logprobs->boolean)
                throw BadRequest("logprobs are not supported");
            if (const Json* format = request.get("response_format"); format && format->type == Json::Object) {
                const Json* type = format->get("type");
                if (!type || type->type != Json::String || type->text != "text")
                    throw BadRequest("only response_format type text is supported");
            }

            options.max_tokens = uint32_t(std::max(1.0, std::min(8192.0, request.number_or("max_tokens", 128))));
            options.sampling.temperature = float(request.number_or("temperature", 1.0));
            options.sampling.top_p = float(request.number_or("top_p", 0.95));
            options.sampling.top_k = uint32_t(std::max(0.0, std::min(1000.0, request.number_or("top_k", 20))));
            if (const Json* seed = request.get("seed")) {
                if (seed->type != Json::Number) throw BadRequest("seed must be a number");
                options.sampling.seed = uint64_t(seed->number);
                options.seeded = true;
            }
            if (const Json* speculation = request.get("speculation")) {
                if (speculation->type != Json::Object)
                    throw BadRequest("speculation must be an object");
                const std::string kind = speculation->string_or("kind", "off");
                if (kind == "off" || kind.empty()) {
                    options.speculation.max_draft_tokens = 0;
                } else if (kind == "suffix") {
                    const double drafts = speculation->number_or("max_draft_tokens", 4);
                    if (drafts < 1 || drafts > 8 || drafts != double(uint32_t(drafts)))
                        throw BadRequest("speculation.max_draft_tokens must be an integer 1..8");
                    options.speculation.max_draft_tokens = uint32_t(drafts);
                    const double suffix = speculation->number_or("max_suffix_length", 8);
                    if (suffix < 2 || suffix > 16 || suffix != double(uint32_t(suffix)))
                        throw BadRequest("speculation.max_suffix_length must be an integer 2..16");
                    options.speculation.max_suffix_length = uint32_t(suffix);
                    const double search = speculation->number_or("search_window", 4096);
                    if (search < 64 || search > 65536 || search != double(uint32_t(search)))
                        throw BadRequest("speculation.search_window must be an integer 64..65536");
                    options.speculation.search_window = uint32_t(search);
                } else if (kind == "mtp") {
                    if (!mtp_available_.load())
                        throw BadRequest("the MTP drafter is not loaded; start the title with STRATA_MTP_PACK");
                    const double drafts = speculation->number_or("max_draft_tokens", 4);
                    if (drafts < 1 || drafts > 8 || drafts != double(uint32_t(drafts)))
                        throw BadRequest("speculation.max_draft_tokens must be an integer 1..8");
                    options.speculation.max_draft_tokens = uint32_t(drafts);
                    const double warm = speculation->number_or("warm_tokens", 0);
                    if (warm < 0 || warm > 131072 || warm != double(uint32_t(warm)))
                        throw BadRequest("speculation.warm_tokens must be an integer 0..131072");
                    options.speculation.mtp_warm_tokens = uint32_t(warm);
                    options.speculation.drafter = SpeculationOptions::UseDrafter::mtp;
                } else {
                    throw BadRequest("unsupported speculation kind: " + kind);
                }
                if (options.speculation.max_draft_tokens && options.sampling.temperature != 0.0f)
                    throw BadRequest("speculation requires temperature 0");
                if (options.speculation.max_draft_tokens && !options.stop.empty())
                    throw BadRequest("speculation is not supported with stop strings");
            }

            bool thinking_set = false, thinking = false;
            if (field_bool(request, "enable_thinking", thinking)) thinking_set = true;
            bool thinking_alias_set = false, thinking_alias = false;
            if (field_bool(request, "thinking", thinking_alias)) thinking_alias_set = true;
            std::string effort;
            bool effort_set = field_string(request, "reasoning_effort", effort);
            if (const Json* kwargs = request.get("chat_template_kwargs")) {
                if (kwargs->type != Json::Object) throw BadRequest("chat_template_kwargs must be an object");
                bool nested = false;
                if (field_bool(*kwargs, "enable_thinking", nested)) {
                    if (thinking_set && thinking != nested)
                        throw BadRequest("enable_thinking conflicts with chat_template_kwargs");
                    thinking = nested;
                    thinking_set = true;
                }
                std::string nested_effort;
                if (field_string(*kwargs, "reasoning_effort", nested_effort)) {
                    if (effort_set && effort != nested_effort)
                        throw BadRequest("reasoning_effort conflicts with chat_template_kwargs");
                    effort = nested_effort;
                    effort_set = true;
                }
            }
            if (thinking_alias_set) {
                if (thinking_set && thinking != thinking_alias)
                    throw BadRequest("enable_thinking conflicts with thinking");
                thinking = thinking_alias;
                thinking_set = true;
            }
            if (thinking_set) options.chat.enable_thinking = thinking;
            bool ignore_eos = false;
            if (field_bool(request, "ignore_eos", ignore_eos)) options.ignore_eos = ignore_eos;
            // Exact prefix reuse is opt-in per request. The server's cap is set
            // by the title from its memory plan; a request can only ask for the
            // feature, never raise the cap.
            bool prefix_cache = false;
            if (field_bool(request, "prefix_cache", prefix_cache)) {
                const uint64_t cap = prefix_cache_cap_.load(std::memory_order_relaxed);
                if (prefix_cache && !cap)
                    throw BadRequest("prefix_cache is not enabled on this server");
                options.prefix_cache.enabled = prefix_cache;
                options.prefix_cache.max_bytes = cap;
            }
            // Opt-in logical route capture, bounded so a response cannot grow
            // without limit. The trace is the model's demand, which a retention
            // study replays; it is not a read log.
            if (const Json* trace = request.get("route_trace")) {
                if (trace->type != Json::Number || trace->number < 0 || trace->number > 65536 ||
                    trace->number != double(uint32_t(trace->number)))
                    throw BadRequest("route_trace must be an integer 0..65536");
                options.route_trace_entries = uint32_t(trace->number);
            }
            // Cache-event capture, bounded. Separate from the route trace so a
            // receipt can show a refused admission performed no read.
            // Title-level default, then the request's own value if it has one.
            options.cache_event_entries = default_cache_events_.load(std::memory_order_relaxed);
            if (const Json* events = request.get("cache_events")) {
                if (events->type != Json::Number || events->number < 0 || events->number > 65536 ||
                    events->number != double(uint32_t(events->number)))
                    throw BadRequest("cache_events must be an integer 0..65536");
                options.cache_event_entries = uint32_t(events->number);
            }
            // Route approximation is a title setting, not a per-request one: it
            // changes memory ownership and the session's construction. A request
            // that asks for it is refused by name instead of being ignored.
            for (const char* key : {"route_tail_rank", "verify_entry_cap", "verify_rank_fold"}) {
                if (request.get(key))
                    throw BadRequest(std::string(key) +
                        " is a title setting (engine.conf), not a request option: it changes "
                        "session construction and the response quality mode");
            }
            // Profiling detail for this request: off, counters or phases. An
            // empty/absent value keeps the title's configured level.
            if (const Json* profile = request.get("profile")) {
                if (profile->type == Json::Null) {
                    // keep the configured level
                } else if (profile->type == Json::String) {
                    Profile::Level level = Profile::Level::off;
                    if (!Profile::parse_level(profile->text, level))
                        throw BadRequest("profile must be one of off, counters, phases");
                    if (level == Profile::Level::off) options.profile_level = GenerateOptions::ProfileLevel::off;
                    else if (level == Profile::Level::counters) options.profile_level = GenerateOptions::ProfileLevel::counters;
                    else options.profile_level = GenerateOptions::ProfileLevel::phases;
                } else {
                    throw BadRequest("profile must be a string or null");
                }
            }
            if (effort_set) {
                if (effort != "xhigh" && effort != "high" && effort != "medium" && effort != "low")
                    throw BadRequest("unsupported reasoning_effort: " + effort);
                options.chat.reasoning_effort = effort;
            }

            const std::vector<ChatMessage> messages = messages_from(request);
            const auto request_start = std::chrono::steady_clock::now();
            options.should_stop = [this, client] { return stopping_.load() || !client_alive(client); };
            GenerateResult result;
            if (!generation_) throw std::runtime_error("generation worker is not running");
            static std::atomic<uint64_t> counter{0};
            const std::string id = "chatcmpl-" + std::to_string(++counter);
            // Streaming: send the SSE header before the first token so the
            // client sees output as it is sampled. The engine only hands over
            // bytes it cannot still retract into a stop match or half a UTF-8
            // character, so a stream can never show text the blocking response
            // would not.
            SseStream stream;
            stream.client = client;
            if (stream_response) {
                if (!stream.begin())
                    throw std::runtime_error("streaming client disconnected before generation");
                options.on_text = [&](const std::string& text) {
                    if (text.empty()) return;
                    std::string chunk = "{\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\","
                                        "\"created\":0,\"model\":\"" + escape(model_name_) +
                                        "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                                        escape(text) + "\"},\"finish_reason\":null}]}";
                    stream.event(chunk);
                };
            }
            // Admission and execution are separate: submit() returns a live
            // cancellation handle before the worker dequeues the job.
            try {
                const auto job = generation_->submit(messages, options);
                generation_->run(job, result);
            } catch (const std::exception& error) {
                if (!stream_response) throw;
                // The SSE header is already sent, so an HTTP error status is no
                // longer possible. Report the failure inside the stream and end
                // it, instead of writing a second response on the same socket.
                std::string detail = "{\"error\":{\"message\":\"" + escape(error.what()) + "\"}}";
                stream.event(detail);
                stream.event("[DONE]");
                stream.finish();
                return;
            }
            const double server_total = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - request_start).count();
            if (stream_response) {
                // Final chunk: empty delta, the stop reason, and the same
                // metrics object the blocking response carries, so a streaming
                // receipt stays auditable.
                std::string tail = "{\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\","
                                   "\"created\":0,\"model\":\"" + escape(model_name_) +
                                   "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" +
                                   (result.stop_reason == "length" ? "length" : "stop") + "\"}],"
                                   "\"usage\":{\"prompt_tokens\":" + std::to_string(result.prompt_tokens) +
                                   ",\"completion_tokens\":" + std::to_string(result.completion_tokens) +
                                   ",\"total_tokens\":" +
                                   std::to_string(result.prompt_tokens + result.completion_tokens) + "}";
                tail += ",\"strata\":{\"queue_ms\":" + number(result.queue_s * 1000.0);
                tail += ",\"prefill_ms\":" + number(result.prefill_s * 1000.0);
                tail += ",\"ttft_ms\":" + number(result.ttft_s * 1000.0);
                tail += ",\"decode_tps\":" + number(result.decode_tps);
                tail += ",\"total_ms\":" + number(result.total_s * 1000.0);
                tail += ",\"stop\":\"" + escape(result.stop_reason) + "\"";
                tail += ",\"evaluated_tokens\":" + std::to_string(result.evaluated_tokens);
                tail += ",\"committed_tokens\":" + std::to_string(result.committed_tokens);
                tail += ",\"build\":\"" + escape(build_id_) + "\"";
                {
                    std::lock_guard<std::mutex> lock(pending_mutex_);
                    if (!health_fields_.empty()) tail += "," + health_fields_;
                }
                tail += "}}";
                stream.event(tail);
                stream.event("[DONE]");
                stream.finish();
                return;
            }
            std::string out = "{\"id\":\"" + id + "\",\"object\":\"chat.completion\",\"created\":0,\"model\":\"";
            out += escape(model_name_);
            out += "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"";
            out += escape(result.text);
            out += "\"},\"finish_reason\":\"";
            out += result.stop_reason == "length" ? "length" : "stop";
            out += "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(result.prompt_tokens);
            out += ",\"completion_tokens\":" + std::to_string(result.completion_tokens);
            out += ",\"total_tokens\":" + std::to_string(result.prompt_tokens + result.completion_tokens) + "}";
            out += ",\"strata\":{\"queue_ms\":" + number(result.queue_s * 1000.0);
            out += ",\"encode_ms\":" + number(result.encode_s * 1000.0);
            out += ",\"prefill_ms\":" + number(result.prefill_s * 1000.0);
            out += ",\"prefill_tps\":" + number(result.prefill_tps);
            out += ",\"ttft_ms\":" + number(result.ttft_s * 1000.0);
            out += ",\"decode_ms\":" + number(result.decode_s * 1000.0);
            out += ",\"decode_tps\":" + number(result.decode_tps);
            out += ",\"total_ms\":" + number(result.total_s * 1000.0);
            out += ",\"server_ms\":" + number(server_total * 1000.0);
            out += ",\"stop\":\"" + escape(result.stop_reason) + "\",\"head_evals\":" + std::to_string(result.head_evaluations);
            out += ",\"evaluated_tokens\":" + std::to_string(result.evaluated_tokens);
            out += ",\"committed_tokens\":" + std::to_string(result.committed_tokens);
            out += ",\"dispatches\":" + std::to_string(result.dispatches) + ",\"submits\":" + std::to_string(result.submits) + ",\"waits\":" + std::to_string(result.waits);
            out += ",\"model_read_bytes\":" + std::to_string(result.model_read_bytes);
            out += ",\"storage_ms\":" + number(result.storage_s * 1000.0);
            out += ",\"trunk_ms\":" + number(result.trunk_s * 1000.0);
            out += ",\"head_ms\":" + number(result.head_s * 1000.0);
            out += ",\"upload_ms\":" + number(result.upload_s * 1000.0);
            out += ",\"submit_ms\":" + number(result.submit_s * 1000.0);
            out += ",\"wait_ms\":" + number(result.wait_s * 1000.0);
            out += ",\"download_ms\":" + number(result.download_s * 1000.0);
            out += ",\"cache_hits\":" + std::to_string(result.cache_hits) + ",\"cache_misses\":" + std::to_string(result.cache_misses);
            out += ",\"cache_evictions\":" + std::to_string(result.cache_evictions) + ",\"cache_entries\":" + std::to_string(result.cache_entries);
            out += ",\"cache_hit_bytes\":" + std::to_string(result.cache_hit_bytes);
            out += ",\"cache_miss_bytes\":" + std::to_string(result.cache_miss_bytes);
            out += ",\"cache_requested_bytes\":" + std::to_string(result.cache_requested_bytes);
            out += ",\"cache_lookups\":" + std::to_string(result.cache_lookups);
            out += ",\"cache_ready_hits\":" + std::to_string(result.cache_ready_hits);
            out += ",\"cache_pending_joins\":" + std::to_string(result.cache_pending_joins);
            out += ",\"cache_admission_success\":" + std::to_string(result.cache_admission_success);
            out += ",\"cache_backpressure\":" + std::to_string(result.cache_backpressure);
            out += ",\"cache_read_started\":" + std::to_string(result.cache_read_started);
            out += ",\"cache_read_completed\":" + std::to_string(result.cache_read_completed);
            out += ",\"cache_read_failed\":" + std::to_string(result.cache_read_failed);
            out += ",\"cache_logical_routes\":" + std::to_string(result.cache_logical_routes);
            out += ",\"cache_distinct_demands\":" + std::to_string(result.cache_distinct_demands);
            out += ",\"cache_cancellations\":" + std::to_string(result.cache_cancellations);
            out += ",\"cache_peak_queue_depth\":" + std::to_string(result.cache_peak_queue_depth);
            out += ",\"cache_service_ms\":" + number(result.cache_service_s * 1000.0);
            out += ",\"cache_service_calls\":" + std::to_string(result.cache_service_calls);
            // Selection work inside the expert cache. It must stay bounded as the
            // cache grows; a per-token figure exposes a scan-based regression.
            out += ",\"cache_selection_steps\":" + std::to_string(result.cache_selection_steps);
            out += ",\"cache_read_batches\":" + std::to_string(result.cache_read_batches);
            out += ",\"cache_prediction_submitted\":" + std::to_string(result.cache_prediction_submitted);
            out += ",\"cache_prediction_hits\":" + std::to_string(result.cache_prediction_hits);
            // The quality mode of this response. `full` means no approximation;
            // anything else names the policy, and the dropped counts make it
            // auditable rather than a claim.
            out += ",\"route_policy\":\"" + escape(result.route_policy) + "\"";
            out += ",\"route_approximate_dropped\":" + std::to_string(result.route_approximate_dropped);
            out += ",\"route_tail_skipped\":" + std::to_string(result.route_tail_skipped);
            // GPU timestamps: a supported=false report is "unavailable", and the
            // reason is carried so nobody reads a missing number as zero time.
            out += ",\"gpu_timestamps\":{\"supported\":";
            out += result.gpu_timestamps_supported ? "true" : "false";
            out += ",\"valid_bits\":" + std::to_string(result.gpu_timestamp_valid_bits);
            out += ",\"period_ns\":" + number(result.gpu_timestamp_period_ns, 3);
            out += ",\"tick_pairs\":" + std::to_string(result.gpu_tick_pairs);
            out += ",\"busy_ms\":" + number(result.gpu_busy_s * 1000.0);
            out += ",\"unavailable\":\"" + escape(result.gpu_timestamp_unavailable) + "\"}";
            // The profile is an embedded JSON object when enabled; it is not a
            // string, so a receipt can read it without double decoding.
            out += ",\"profile_level\":\"" + escape(result.profile_level) + "\"";
            if (!result.profile_json.empty()) out += ",\"profile\":" + result.profile_json;
            out += ",\"build\":\"" + escape(build_id_) + "\"";
            {
                std::lock_guard<std::mutex> lock(pending_mutex_);
                if (!health_fields_.empty()) out += "," + health_fields_;
            }
            out += ",\"planned_bytes\":" + std::to_string(result.planned_bytes);
            out += ",\"checkpoint_bytes\":" + std::to_string(result.planned_checkpoint_bytes);
            out += ",\"cpu_reserved_bytes\":" + std::to_string(result.cpu_reserved_bytes);
            out += ",\"gpu_allocated_bytes\":" + std::to_string(result.gpu_allocated_bytes);
            out += ",\"gpu_peak_allocated_bytes\":" + std::to_string(result.gpu_peak_allocated_bytes);
            out += ",\"gpu_allocation_limit\":" + std::to_string(result.gpu_allocation_limit);
            out += ",\"planned_qsa_gpu_bytes\":" + std::to_string(result.planned_qsa_gpu_bytes);
            out += ",\"dense_resident_bytes\":" + std::to_string(result.dense_resident_bytes);
            out += ",\"expert_cache_slots\":" + std::to_string(result.expert_cache_slots);
            out += ",\"prefix_cache_hits\":" + std::to_string(result.prefix_cache_hits);
            out += ",\"prefix_cache_reused_tokens\":" + std::to_string(result.prefix_cache_reused_tokens);
            out += ",\"prefix_cache_bytes\":" + std::to_string(result.prefix_cache_bytes);
            // Route capture is opt-in; the array is omitted when empty so a
            // normal chat response stays small.
            if (!result.route_trace.empty()) {
                out += ",\"route_trace\":[";
                for (size_t i = 0; i < result.route_trace.size(); ++i) {
                    if (i) out += ',';
                    out += std::to_string(result.route_trace[i]);
                }
                out += "]";
            }
            if (!result.cache_events.empty()) {
                out += ",\"cache_event_trace\":[";
                for (size_t i = 0; i < result.cache_events.size(); ++i) {
                    if (i) out += ',';
                    out += std::to_string(result.cache_events[i]);
                }
                out += "]";
            }
            // Raw committed IDs make a receipt auditable without re-tokenizing
            // the decoded text (EOS/stop/ignore_eos cases differ).
            out += ",\"token_ids\":[";
            for (size_t i = 0; i < result.ids.size(); ++i) {
                if (i) out += ',';
                out += std::to_string(result.ids[i]);
            }
            out += "]";
            out += ",\"speculation\":{\"kind\":\"";
            out += result.mtp_enabled ? "mtp"
                                      : (options.speculation.max_draft_tokens ? "suffix" : "off");
            out += "\",\"steps\":" + std::to_string(result.speculation_steps);
            out += ",\"draft_tokens\":" + std::to_string(result.draft_tokens);
            out += ",\"accepted_drafts\":" + std::to_string(result.accepted_drafts);
            out += ",\"rejected_drafts\":" + std::to_string(result.rejected_drafts);
            out += ",\"rollbacks\":" + std::to_string(result.rollbacks);
            out += ",\"replayed_tokens\":" + std::to_string(result.replayed_tokens);
            out += ",\"draft_ms\":" + number(result.draft_s * 1000.0);
            out += ",\"verify_ms\":" + number(result.verify_s * 1000.0);
            if (result.mtp_enabled) {
                out += ",\"mtp_drafts\":" + std::to_string(result.mtp_drafts);
                out += ",\"mtp_note\":\"" + escape(result.mtp_note) + "\"";
                out += ",\"mtp_read_bytes\":" + std::to_string(result.mtp_read_bytes);
                out += ",\"mtp_bridge_confirmations\":" + std::to_string(result.mtp_bridge_confirmations);
                out += ",\"mtp_unconfirmed_cells\":" + std::to_string(result.mtp_unconfirmed_cells);
                out += ",\"mtp_trailing_cells\":" + std::to_string(result.mtp_trailing_cells);
            }
            out += "}";
            out += "}}";
            respond(client, 200, out);
            return;
        }
        respond(client, 404, "{\"error\":{\"message\":\"not found\"}}");
    } catch (const BadRequest& error) {
        respond(client, 400, "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" +
                                     escape(error.what()) + "\"}}");
    } catch (const RequestError& error) {
        respond(client, 400, "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" +
                                     escape(error.what()) + "\"}}");
    } catch (const QueueFull& error) {
        respond(client, 503, "{\"error\":{\"type\":\"server_busy\",\"message\":\"" +
                                     escape(error.what()) + "\"}}");
    } catch (const GenerationCancelled& error) {
        respond(client, 503, "{\"error\":{\"type\":\"cancelled\",\"message\":\"" +
                                     escape(error.what()) + "\"}}");
    } catch (const CapacityError& error) {
        respond(client, 400, "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" +
                                     escape(error.what()) + "\"}}");
    } catch (const std::exception& error) {
        respond(client, 500, "{\"error\":{\"message\":\"" + escape(error.what()) + "\"}}");
    }
}

} // namespace ps5_native
