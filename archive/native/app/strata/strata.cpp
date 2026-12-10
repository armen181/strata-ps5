// ps5-homebrew-ui - Design "Strata": the state of a local model server.
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The screen the app opens on: a bento grid of the things a person needs to
// know before they send a prompt. It reads like the Strata web UI, not like a
// settings menu: the model, the engine, the API, storage, the serving state
// and the address, each on one tile. Cross opens the focused tile's facts in
// a panel over the grid; Circle closes it.
//
// The values are the shape of the real data (a static demo snapshot here);
// wiring them to the host means replacing the constants below.

#include "concepts/concepts.hpp"

#include "strata_live.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <span>
#include <string>

namespace hui::concepts
{

namespace
{

using gfx::Align;
using gfx::Color;
using gfx::Rect;

// ---- the design language ---------------------------------------------------

const Color kInk = Color::rgb(0xeef3ff);
const Color kBlack = Color::rgb(0x05070d);
const Color kPanelTop = Color::rgb(0x151d30);
const Color kPanelBottom = Color::rgb(0x0b111d);
const Color kCyan = Color::rgb(0x5ad8ff);
const Color kLime = Color::rgb(0xa9f06a);
const Color kAmber = Color::rgb(0xffc45a);
const Color kRose = Color::rgb(0xff7fa1);
const Color kMuted = Color::rgb(0xa8b4cc);
const Color kFaint = Color::rgb(0x7d8aa4);
const Color kGreen = Color::rgb(0x62e08a);

constexpr float kMutedAlpha = 0.86f;
constexpr float kFaintAlpha = 0.55f;
constexpr float kGridX = 96.0f;
constexpr float kGridY = 196.0f;
constexpr float kGridW = 1728.0f;
constexpr float kGridH = 754.0f;
constexpr float kGap = 20.0f;
constexpr float kRadius = 26.0f;
constexpr float kPad = 28.0f;
constexpr float kLabelSize = 16.0f;
constexpr float kFooterY = 1016.0f;

constexpr const char *kFooter =
    "D-pad  move      Cross  details      Circle  back";

// Tile geometry: a twelve-column, three-row grid.
constexpr int kTileCount = 6;

enum Tile : int
{
    kModel = 0,
    kEngine,
    kApi,
    kStorage,
    kStatus,
    kNetwork,
};

struct TileSpec
{
    const char *label;
    const char *headline;
    const char *big;
    const char *unit;
    const char *lines[3];
    int column, row, columns, rows;
    std::uint32_t accent;
    const char *detail[4];
};

// The strings drawn each frame come from the engine thread, not the static
// TileSpec above (which keeps the layout, label and accent).
struct LiveText
{
    std::string headline;
    std::string big;
    std::string unit;
    std::string lines[3];
    std::string detail[4];
    Color state_color = kGreen;
};

constexpr TileSpec kTiles[kTileCount] = {
    {"MODEL", "The model on the GPU", "Qwen3.8-Flash-Next", "", 
     {"IQ2_XS . 68.0 GB on disk", "Context 32K tokens", "Loaded from /data"},
     0, 0, 5, 2, 0x5ad8ff,
     {"Family      Qwen3.8-Flash-Next", "Quant       IQ2_XS", "Weights     68,026,093,024 bytes",
      "Context     32,768 tokens"}},
    {"ENGINE", "What runs the model", "Vulkan 1.3", "",
     {"RADV on NAVI21", "12 GiB direct memory", "Decode 0.5 tok/s"},
     5, 0, 4, 1, 0xa9f06a,
     {"Backend     Vulkan 1.3", "Driver      RADV (Mesa)", "GPU         NAVI21, 16 GiB",
      "Decode      0.5 tok/s (measured run)"}},
    {"API", "How apps talk to it", "/v1", "",
     {"OpenAI compatible", "No API key", "Native sampler"},
     9, 0, 3, 1, 0xffc45a,
     {"Base URL    http://<ps5-ip>:8080/v1", "Chat        POST /v1/chat/completions",
      "Streaming   not implemented", "Key         none (LAN only)"}},
    {"STORAGE", "Where the weights live", "68.0 GB", "model",
     {"44 GB free of 625 GB", "2 shards, hash verified", "Copied to /data/strata"},
     5, 1, 4, 1, 0xff7fa1,
     {"Model       68.0 GB", "Free        44 GB", "Data dir    /data/strata/models",
      "Checks      both shards SHA-256 verified"}},
    {"STATUS", "The server right now", "Serving", "",
     {"Model loaded", "Inference on :8080", "API ready"},
     9, 1, 3, 2, 0x5ad8ff,
     {"State       Serving", "Model       Qwen3.8-Flash-Next", "Endpoint    /v1/chat/completions",
      "Clients     API"}},
    {"NETWORK", "How the console is reached", "<ps5-ip>:8080", "",
     {"OpenAI API  /v1", "LAN access on", "Cloudflare off"},
     0, 2, 9, 1, 0xeef3ff,
     {"Bind        0.0.0.0:8080", "API         http://<ps5-ip>:8080/v1",
      "LAN access  on", "Tunnel      off"}},
};

Color accent_of(int tile)
{
    return Color::rgb(kTiles[tile].accent);
}

Rect tile_rect(int tile)
{
    const TileSpec &spec = kTiles[tile];
    const float column = (kGridW - 11.0f * kGap) / 12.0f;
    const float row = (kGridH - 2.0f * kGap) / 3.0f;
    return {kGridX + static_cast<float>(spec.column) * (column + kGap),
            kGridY + static_cast<float>(spec.row) * (row + kGap),
            static_cast<float>(spec.columns) * (column + kGap) - kGap,
            static_cast<float>(spec.rows) * (row + kGap) - kGap};
}

// The same spatial score the kit's dashboard uses: enough to move between
// tiles of different sizes with the D-pad.
constexpr float kMissPenalty = 2.0f;
constexpr float kCentrePull = 0.25f;

int spatial_next(std::span<const Rect> rects, int from, Direction direction)
{
    if (direction == Direction::none || from < 0 || from >= static_cast<int>(rects.size()))
        return -1;
    const bool horizontal = direction == Direction::left || direction == Direction::right;
    const float sign = direction == Direction::right || direction == Direction::down ? 1.0f : -1.0f;
    const auto main_low = [horizontal](const Rect &r) { return horizontal ? r.x : r.y; };
    const auto main_size = [horizontal](const Rect &r) { return horizontal ? r.w : r.h; };
    const auto cross_low = [horizontal](const Rect &r) { return horizontal ? r.y : r.x; };
    const auto cross_size = [horizontal](const Rect &r) { return horizontal ? r.h : r.w; };

    const Rect &origin = rects[static_cast<std::size_t>(from)];
    const float leading = sign > 0.0f ? main_low(origin) + main_size(origin) : main_low(origin);
    int best = -1;
    float best_score = 0.0f;
    for (int i = 0; i < static_cast<int>(rects.size()); ++i)
    {
        if (i == from)
            continue;
        const Rect &candidate = rects[static_cast<std::size_t>(i)];
        const float centre = main_low(candidate) + main_size(candidate) * 0.5f;
        if ((centre - leading) * sign <= 0.0f)
            continue;
        const float facing =
            sign > 0.0f ? main_low(candidate) : main_low(candidate) + main_size(candidate);
        const float along = std::max(0.0f, (facing - leading) * sign);
        const float miss =
            std::max({0.0f, cross_low(candidate) - (cross_low(origin) + cross_size(origin)),
                      cross_low(origin) - (cross_low(candidate) + cross_size(candidate))});
        const float offset = std::fabs((cross_low(candidate) + cross_size(candidate) * 0.5f) -
                                       (cross_low(origin) + cross_size(origin) * 0.5f));
        const float score = along + kMissPenalty * miss + kCentrePull * offset;
        if (best < 0 || score < best_score - 0.01f)
        {
            best = i;
            best_score = score;
        }
    }
    return best;
}

constexpr app::TourStep kTour[] = {
    {0.9f, 0, Direction::right, "focus"},
    {0.4f, action_bit(Action::confirm)},
    {0.6f, 0, Direction::none, "detail"},
    {0.6f, action_bit(Action::back)},
    {0.4f, 0, Direction::down},
    {0.4f, 0, Direction::right},
    {0.9f, 0, Direction::none, "status"},
};

// ---- the screen -------------------------------------------------------------

class Strata final : public app::Concept
{
  public:
    explicit Strata(app::Context &context) : context_(context) {}

    const app::ConceptInfo &info() const override
    {
        static constexpr const char *kTechniques[] = {
            "A bento grid of the server's state: model, engine, API, storage, status, network",
            "Spatial D-pad focus across tiles of different sizes",
            "A detail panel over the grid, opened with Cross and closed with Circle",
            "Live uptime and request counters in a monospaced face",
        };
        static const app::ConceptInfo kInfo{"strata", "Strata",
                                            "Your model, your machine, at a glance",
                                            "src/concepts/strata.cpp",
                                            audio::SoundSet::glass, Color::rgb(0x5ad8ff),
                                            kTechniques};
        return kInfo;
    }

    void enter() override
    {
        refresh_live();
        time_ = 0.0f;
        focus_ = kModel;
        detail_ = false;
        entered_ = 0.0f;
    }

    void update(const InputFrame &input, float dt, app::Feedback &feedback) override
    {
        refresh_live();
        time_ += dt;
        entered_ = std::min(1.0f, entered_ + dt * 2.4f);

        if (input.nav != Direction::none)
        {
            if (detail_)
            {
                feedback.play(audio::Cue::focus, 1.0f, 0.0f, 0.7f);
            }
            else
            {
                std::array<Rect, kTileCount> rects{};
                for (int i = 0; i < kTileCount; ++i)
                    rects[static_cast<std::size_t>(i)] = tile_rect(i);
                const int next =
                    spatial_next(std::span<const Rect>(rects.data(), rects.size()), focus_,
                                 input.nav);
                if (next >= 0 && next != focus_)
                {
                    feedback.play(audio::Cue::focus, 1.0f,
                                  (static_cast<float>(next) / (kTileCount - 1)) * 1.2f - 0.6f);
                    focus_ = next;
                }
                else
                {
                    feedback.play(audio::Cue::invalid, 1.0f, 0.0f, 0.5f);
                }
            }
        }

        if (input.is_pressed(Action::confirm) && !detail_)
        {
            detail_ = true;
            feedback.play(audio::Cue::modal_open, 1.0f, 0.0f, 0.8f);
            feedback.rumble(0.12f, 0.05f);
        }
        else if ((input.is_pressed(Action::back) || input.is_pressed(Action::confirm)) && detail_)
        {
            detail_ = false;
            feedback.play(audio::Cue::back);
        }
    }

    void refresh_live()
    {
        strata_live_status(&status_);
        const auto gb = [](uint64_t bytes) {
            char text[32];
            std::snprintf(text, sizeof(text), "%.1f", double(bytes) / 1e9);
            return std::string(text);
        };
        const auto gib = [](uint64_t bytes) {
            char text[32];
            std::snprintf(text, sizeof(text), "%.1f", double(bytes) / 1073741824.0);
            return std::string(text);
        };
        const auto uptime = [](uint64_t seconds) {
            char text[32];
            std::snprintf(text, sizeof(text), "%02llu:%02llu:%02llu",
                          static_cast<unsigned long long>(seconds / 3600),
                          static_cast<unsigned long long>((seconds / 60) % 60),
                          static_cast<unsigned long long>(seconds % 60));
            return std::string(text);
        };
        const char *state_text = status_.state == StrataLiveStatus::serving ? "Serving"
                                : status_.state == StrataLiveStatus::loading ? "Loading"
                                : status_.state == StrataLiveStatus::failed   ? "Error"
                                                                             : "Idle";
        const Color state_color = status_.state == StrataLiveStatus::serving ? kGreen
                                : status_.state == StrataLiveStatus::loading ? kAmber
                                : status_.state == StrataLiveStatus::failed   ? kRose : kCyan;
        const std::string model = status_.model[0] ? status_.model
                                  : status_.state == StrataLiveStatus::idle ? "No engine"
                                                                            : "Qwen3.8-Flash-Next";
        const std::string quant = status_.quant[0] ? status_.quant
                                  : status_.state == StrataLiveStatus::idle ? "-" : "IQ2_XS";
        const uint64_t bytes = status_.model_bytes ? status_.model_bytes
                              : status_.state == StrataLiveStatus::idle ? 0 : 68026093024ULL;
        const uint32_t context = status_.context ? status_.context
                                : status_.state == StrataLiveStatus::idle ? 0 : 32768;
        const std::string context_text = context ? std::to_string(context / 1024) + "K" : "-";
        const std::string lan = status_.lan[0] ? status_.lan : "0.0.0.0";
        const uint16_t port = status_.port ? status_.port : 8080;
        const std::string address = lan + ":" + std::to_string(port);
        const std::string free_gb = status_.data_total ? gb(status_.data_free) : "-";
        const std::string direct_used = status_.direct_total ? gib(status_.direct_used) : "-";
        const std::string direct_total = status_.direct_total ? gib(status_.direct_total) : "-";
        const bool queued = status_.phase == StrataLiveStatus::phase_queued;
        const bool prefilling = status_.phase == StrataLiveStatus::phase_prefill;
        const bool decoding = status_.phase == StrataLiveStatus::phase_decode;
        const bool finished = status_.phase == StrataLiveStatus::phase_done;
        const bool request_error = status_.phase == StrataLiveStatus::phase_error;
        const std::string prefill = prefilling
            ? "Prefill " + std::to_string(status_.prefill_done) + "/" + std::to_string(status_.prefill_total) +
              (status_.prefill_tps > 0.05 ? " . " + std::to_string(int(status_.prefill_tps + 0.5)) + " t/s" : "")
            : std::string();
        char tps_text[32] = "idle";
        if (status_.decode_tps >= 0.05)
            std::snprintf(tps_text, sizeof(tps_text), "%.1f", status_.decode_tps);
        char ttft_text[32] = "-";
        if (status_.ttft_s > 0)
            std::snprintf(ttft_text, sizeof(ttft_text), "%.0f ms", status_.ttft_s * 1000.0);
        char total_text[32] = "-";
        if (status_.total_s > 0)
            std::snprintf(total_text, sizeof(total_text), "%.1f s", status_.total_s);

        auto &model_tile = live_[kModel];
        model_tile.headline = "The model on the GPU";
        model_tile.big = model;
        model_tile.unit.clear();
        model_tile.lines[0] = quant + " . " + gb(bytes) + " GB on disk";
        model_tile.lines[1] = "Context " + context_text + " tokens";
        model_tile.lines[2] = status_.state == StrataLiveStatus::serving ? "Loaded from /data"
                            : status_.state == StrataLiveStatus::loading ? "Loading from /data"
                            : status_.state == StrataLiveStatus::failed   ? "Engine error"
                                                                         : "Engine not running";
        model_tile.detail[0] = "Family      " + model;
        model_tile.detail[1] = "Quant       " + quant;
        model_tile.detail[2] = "Weights     " + std::to_string(bytes) + " bytes";
        model_tile.detail[3] = "Context     " + std::to_string(context) + " tokens";
        model_tile.state_color = state_color;

        auto &engine_tile = live_[kEngine];
        engine_tile.headline = "What runs the model";
        engine_tile.big = status_.backend[0] ? status_.backend : "Vulkan 1.3";
        engine_tile.unit.clear();
        engine_tile.lines[0] = status_.gpu[0] ? status_.gpu : "RADV NAVI21";
        engine_tile.lines[1] = status_.direct_total ? "Direct (est.) " + direct_used + " / " + direct_total + " GiB"
                                                   : "Direct memory n/a";
        engine_tile.lines[2] = queued ? "Queued"
            : prefilling ? prefill
            : decoding ? std::string("Decode ") + tps_text + " tok/s"
            : finished && status_.decode_tps > 0.05 ? std::string("Last ") + tps_text + " tok/s"
            : "Decode idle";
        engine_tile.detail[0] = "Backend     " + engine_tile.big;
        engine_tile.detail[1] = "Driver      RADV (Mesa)";
        engine_tile.detail[2] = "GPU         " + engine_tile.lines[0];
        engine_tile.detail[3] = prefilling ? "Prefill     " + std::to_string(status_.prefill_done) + "/" +
                                                std::to_string(status_.prefill_total) + " . " +
                                                std::to_string(int(status_.prefill_tps + 0.5)) + " t/s"
                                          : std::string("Decode      ") + tps_text + " tok/s . TTFT " + ttft_text;
        engine_tile.state_color = kLime;

        auto &api_tile = live_[kApi];
        api_tile.headline = "How apps talk to it";
        api_tile.big = "/v1";
        api_tile.unit.clear();
        api_tile.lines[0] = "OpenAI compatible";
        api_tile.lines[1] = status_.api_key ? "API key set" : "No API key";
        api_tile.lines[2] = status_.streaming ? "Streaming on" : "Streaming off";
        api_tile.detail[0] = "Base URL    http://" + address + "/v1";
        api_tile.detail[1] = "Chat        POST /v1/chat/completions";
        api_tile.detail[2] = "Messages    not implemented";
        api_tile.detail[3] = status_.api_key ? "Key         set" : "Key         none (LAN only)";
        api_tile.state_color = kAmber;

        auto &storage_tile = live_[kStorage];
        storage_tile.headline = "Where the weights live";
        storage_tile.big = gb(bytes) + " GB";
        storage_tile.unit = "model";
        storage_tile.lines[0] = free_gb + " GB free for the app";
        storage_tile.lines[1] = "2 shards, hash verified";
        storage_tile.lines[2] = "Copied to /data";
        storage_tile.detail[0] = "Model       " + gb(bytes) + " GB";
        storage_tile.detail[1] = "Free        " + free_gb + " GB (app quota)";
        storage_tile.detail[2] = "Data dir    /data/strata/models";
        storage_tile.detail[3] = "Checks      both shards verified";
        storage_tile.state_color = kRose;

        auto &status_tile = live_[kStatus];
        status_tile.headline = "The server right now";
        status_tile.big = request_error ? "Error" : state_text;
        status_tile.unit.clear();
        status_tile.lines[0] = queued ? "Queued" : prefilling ? prefill : decoding ? std::string("Decode ") + tps_text + " tok/s"
                             : finished ? std::string("Last request done . ") + total_text
                             : request_error ? "Request error" : "Uptime " + uptime(status_.uptime_s);
        status_tile.lines[1] = "Requests " + std::to_string(status_.requests);
        status_tile.lines[2] = "Tokens " + std::to_string(status_.completion_tokens);
        status_tile.detail[0] = "State       " + std::string(request_error ? "Request error" : state_text);
        status_tile.detail[1] = "Model       " + model;
        status_tile.detail[2] = prefilling ? "Prefill     " + std::to_string(status_.prefill_done) + "/" +
                                                 std::to_string(status_.prefill_total) + " . " +
                                                 std::to_string(int(status_.prefill_tps + 0.5)) + " t/s"
                                           : "TTFT        " + std::string(ttft_text);
        status_tile.detail[3] = request_error ? "Error       " + std::string(status_.error)
                                           : "Decode      " + std::string(tps_text) + " tok/s . Total " + total_text;
        status_tile.state_color = request_error ? kRose : state_color;

        auto &network_tile = live_[kNetwork];
        network_tile.headline = "How the console is reached";
        network_tile.big = address;
        network_tile.unit.clear();
        network_tile.lines[0] = "OpenAI API  /v1";
        network_tile.lines[1] = "LAN access on";
        network_tile.lines[2] = "Cloudflare off";
        network_tile.detail[0] = "Bind        0.0.0.0:" + std::to_string(port);
        network_tile.detail[1] = "API         http://" + address + "/v1";
        network_tile.detail[2] = "LAN access  on";
        network_tile.detail[3] = "Tunnel      off";
        network_tile.state_color = kInk;
    }

    void draw(app::Frame &frame) const override
    {
        draw_backdrop(frame);
        frame.scene.push_opacity(0.25f + 0.75f * entered_);
        draw_header(frame.scene);
        for (int i = 0; i < kTileCount; ++i)
            draw_tile(frame.scene, i);
        draw_footer(frame.scene);
        frame.scene.pop_opacity();
        if (detail_)
            draw_detail(frame.overlay);
    }

    std::span<const app::TourStep> tour() const override
    {
        return kTour;
    }

  private:
    void draw_backdrop(app::Frame &frame) const
    {
        frame.backdrop.mode = gfx::BackdropMode::gradient;
        frame.backdrop.colors[0] = Color::rgb(0x05070d);
        frame.backdrop.colors[1] = Color::rgb(0x0b1322);
        frame.backdrop.colors[2] = Color::rgb(0x16324a);
        frame.backdrop.params[0] = 0.72f; // highlight x
        frame.backdrop.params[1] = 0.16f; // highlight y
        frame.backdrop.params[2] = 0.55f; // strength
        frame.backdrop.time = time_;
    }

    void draw_header(gfx::DrawList &list) const
    {
        ui::text(list, context_.fonts.display, "Strata", 96.0f, 116.0f, 54.0f, kInk,
                 Align::left, 0.0f);
        ui::text(list, context_.fonts.regular, "Your model, your machine, at a glance", 300.0f,
                 112.0f, 23.0f, kMuted.with_alpha(kMutedAlpha));

        // The serving pill, top right: the engine's current state.
        const char *state = status_.state == StrataLiveStatus::serving ? "SERVING"
                          : status_.state == StrataLiveStatus::loading ? "LOADING"
                          : status_.state == StrataLiveStatus::failed   ? "ERROR" : "IDLE";
        const Color state_color = status_.state == StrataLiveStatus::serving ? kGreen
                                : status_.state == StrataLiveStatus::loading ? kAmber
                                : status_.state == StrataLiveStatus::failed   ? kRose : kCyan;
        const Rect pill{1424.0f, 74.0f, 400.0f, 58.0f};
        list.rounded_rect(pill, 29.0f, Color::rgb(0x0c111d, 0.92f));
        list.circle(pill.x + 34.0f, pill.cy(), 7.0f, state_color);
        ui::text(list, context_.fonts.semibold, state, pill.x + 56.0f, pill.cy() + 9.0f,
                 19.0f, state_color, Align::left, 1.6f);
        ui::text(list, context_.fonts.mono, live_[kNetwork].big.c_str(), pill.x + pill.w - 24.0f,
                 pill.cy() + 8.0f, 17.0f, kInk.with_alpha(0.75f), Align::right);

        // A thin rule ties the header to the grid.
        list.line(96.0f, 146.0f, 1824.0f, 146.0f, 1.0f, kInk.with_alpha(0.10f));
    }

    void draw_tile(gfx::DrawList &list, int index) const
    {
        const TileSpec &spec = kTiles[index];
        const LiveText &view = live_[index];
        const Rect rect = tile_rect(index);
        const Color accent = accent_of(index);
        const bool focused = index == focus_;
        const float lift = focused ? 1.0f : 0.0f;

        if (focused)
        {
            list.shadow(rect.inset(-2.0f), kRadius + 2.0f, 26.0f,
                        accent.with_alpha(0.16f * lift));
        }
        list.gradient_rect(rect, kRadius, kPanelTop, kPanelBottom);
        list.bordered_rect(rect, kRadius, Color::rgb(0x000000, 0.0f), 1.5f,
                           focused ? accent.with_alpha(0.9f) : kInk.with_alpha(0.10f));
        if (focused)
        {
            // The focus mark: a short accent bar on the top-left corner.
            list.rounded_rect({rect.x + kPad, rect.y + 14.0f, 46.0f, 3.0f}, 2.0f, accent);
        }

        const float left = rect.x + kPad;
        const float right = rect.x + rect.w - kPad;
        ui::text(list, context_.fonts.semibold, spec.label, left, rect.y + 46.0f, kLabelSize,
                 accent.with_alpha(0.92f), Align::left, 2.2f);

        // Each family gets one strong value; the tile's second line explains it.
        if (index == kModel)
        {
            ui::text(list, context_.fonts.display, view.big.c_str(), left, rect.y + 126.0f, 44.0f, kInk);
            ui::text(list, context_.fonts.regular, view.lines[0].c_str(), left, rect.y + 166.0f, 21.0f,
                     kMuted.with_alpha(kMutedAlpha));
            ui::text(list, context_.fonts.regular, view.lines[1].c_str(), left, rect.y + 200.0f, 21.0f,
                     kMuted.with_alpha(kMutedAlpha));
            ui::text(list, context_.fonts.regular, view.lines[2].c_str(), left, rect.y + 234.0f, 21.0f,
                     kMuted.with_alpha(kMutedAlpha));
            // The engine's state, bottom right.
            const Rect chip{right - 148.0f, rect.y + rect.h - 62.0f, 148.0f, 40.0f};
            const char *chip_text = status_.state == StrataLiveStatus::serving ? "READY"
                                  : status_.state == StrataLiveStatus::loading ? "LOADING"
                                  : status_.state == StrataLiveStatus::failed   ? "ERROR" : "IDLE";
            list.rounded_rect(chip, 20.0f, view.state_color.with_alpha(0.14f));
            ui::text(list, context_.fonts.semibold, chip_text, chip.x + 20.0f, chip.cy() + 7.0f,
                     15.0f, view.state_color, Align::left, 1.8f);
            // Direct memory, bottom left: the real pool the title owns.
            char memory[96];
            if (status_.direct_total)
                std::snprintf(memory, sizeof(memory), "DIRECT EST. %.1f / %.1f GiB",
                              double(status_.direct_used) / 1073741824.0,
                              double(status_.direct_total) / 1073741824.0);
            else
                std::snprintf(memory, sizeof(memory), "DIRECT MEMORY n/a");
            const float mem_frac = status_.direct_total
                ? std::min(1.0f, float(status_.direct_used) / float(status_.direct_total)) : 0.0f;
            const Rect track{left, rect.y + rect.h - 36.0f, 340.0f, 7.0f};
            list.rounded_rect(track, 4.0f, kInk.with_alpha(0.10f));
            list.rounded_rect({track.x, track.y, track.w * mem_frac, track.h}, 4.0f, kCyan);
            ui::text(list, context_.fonts.mono, memory, left,
                     rect.y + rect.h - 54.0f, 15.0f, kFaint.with_alpha(kFaintAlpha));
            return;
        }

        if (index == kStatus)
        {
            ui::text(list, context_.fonts.display, view.big.c_str(), left, rect.y + 118.0f, 42.0f, view.state_color);
            ui::text(list, context_.fonts.regular, view.lines[0].c_str(), left, rect.y + 162.0f, 20.0f,
                     kMuted.with_alpha(kMutedAlpha));
            ui::text(list, context_.fonts.regular, view.lines[1].c_str(), left, rect.y + 194.0f, 20.0f,
                     kMuted.with_alpha(kMutedAlpha));
            ui::text(list, context_.fonts.regular, view.lines[2].c_str(), left, rect.y + 226.0f, 20.0f,
                     kMuted.with_alpha(kMutedAlpha));
            // Tokens generated per second, the last twenty seconds.
            ui::text(list, context_.fonts.semibold, "TOKENS / SEC", left, rect.y + 300.0f,
                     13.0f, kFaint.with_alpha(kFaintAlpha), Align::left, 1.8f);
            constexpr int kBars = 20;
            uint16_t values[kBars] = {};
            uint16_t maximum = 1;
            for (int i = 0; i < kBars; ++i)
            {
                values[i] = status_.history[(status_.history_head + 32 - kBars + i) % 32];
                maximum = std::max(maximum, values[i]);
            }
            const float bar_w = (rect.w - 2.0f * kPad) / kBars - 4.0f;
            for (int i = 0; i < kBars; ++i)
            {
                const float h = values[i] ? 8.0f + 60.0f * float(values[i]) / float(maximum) : 5.0f;
                const float x = left + static_cast<float>(i) * (bar_w + 4.0f);
                list.rounded_rect({x, rect.y + rect.h - 40.0f - h, bar_w, h}, 3.0f,
                                  kGreen.with_alpha(values[i] ? 0.78f : 0.20f));
            }
            return;
        }

        ui::text(list, context_.fonts.display, view.big.c_str(), left, rect.y + 120.0f, 38.0f, kInk);
        if (!view.unit.empty())
            ui::text(list, context_.fonts.regular, view.unit.c_str(), right, rect.y + 120.0f, 19.0f,
                     kFaint.with_alpha(kFaintAlpha), Align::right);

        if (index == kNetwork)
        {
            // The address is the headline; the way to open it sits on the right.
            ui::text(list, context_.fonts.regular, view.lines[0].c_str(), left, rect.y + 160.0f, 20.0f,
                     kMuted.with_alpha(kMutedAlpha));
            ui::text(list, context_.fonts.regular, view.lines[1].c_str(), left, rect.y + 190.0f, 20.0f,
                     kMuted.with_alpha(kMutedAlpha));
            ui::text(list, context_.fonts.regular, view.lines[2].c_str(), left, rect.y + 220.0f, 20.0f,
                     kMuted.with_alpha(kMutedAlpha));
            const Rect chip{right - 300.0f, rect.y + rect.h * 0.5f - 30.0f, 300.0f, 60.0f};
            list.rounded_rect(chip, 30.0f, kInk.with_alpha(0.06f));
            list.bordered_rect(chip, 30.0f, Color::rgb(0x000000, 0.0f), 1.0f,
                               kInk.with_alpha(0.16f));
            ui::text(list, context_.fonts.semibold, "API READY", chip.cx(), chip.cy() + 8.0f,
                     18.0f, kInk, Align::center, 1.8f);
            return;
        }

        const int lines = index == kStorage ? 2 : 3;
        float y = rect.y + 160.0f;
        for (int i = 0; i < lines; ++i)
        {
            const char *line = view.lines[i].c_str();
            if (line[0] == '\0')
                continue;
            ui::text(list, context_.fonts.regular, line, left, y, 20.0f,
                     kMuted.with_alpha(kMutedAlpha));
            y += 30.0f;
        }

        if (index == kStorage)
        {
            const Rect track{left, rect.y + rect.h - 30.0f, rect.w - 2.0f * kPad, 8.0f};
            list.rounded_rect(track, 4.0f, kInk.with_alpha(0.10f));
            const uint64_t model_bytes = status_.model_bytes ? status_.model_bytes
                : status_.state == StrataLiveStatus::idle ? 0 : 68026093024ULL;
            const uint64_t app_total = model_bytes + status_.data_free;
            const float used_frac = app_total ? std::min(1.0f, float(model_bytes) / float(app_total)) : 0.0f;
            list.rounded_rect({track.x, track.y, track.w * used_frac, track.h}, 4.0f, kRose);
        }
    }

    void draw_footer(gfx::DrawList &list) const
    {
        ui::text(list, context_.fonts.regular, kFooter, 96.0f, kFooterY, 19.0f,
                 kFaint.with_alpha(kFaintAlpha));
        ui::text(list, context_.fonts.mono, "strata 0.2.9   native engine . live", 1824.0f, kFooterY, 17.0f,
                 kFaint.with_alpha(kFaintAlpha), Align::right);
    }

    void draw_detail(gfx::DrawList &list) const
    {
        const TileSpec &spec = kTiles[focus_];
        const LiveText &view = live_[focus_];
        const Color accent = accent_of(focus_);
        list.rounded_rect({0.0f, 0.0f, gfx::kVirtualWidth, gfx::kVirtualHeight}, 0.0f,
                          kBlack.with_alpha(0.58f));
        const Rect panel{150.0f, 236.0f, 1620.0f, 600.0f};
        list.shadow(panel.inset(-2.0f), 36.0f, 44.0f, accent.with_alpha(0.20f));
        list.gradient_rect(panel, 36.0f, Color::rgb(0x18213a), Color::rgb(0x0b111d));
        list.bordered_rect(panel, 36.0f, Color::rgb(0x000000, 0.0f), 1.5f,
                           accent.with_alpha(0.55f));

        ui::text(list, context_.fonts.semibold, spec.label, panel.x + 56.0f, panel.y + 66.0f,
                 17.0f, accent, Align::left, 2.4f);
        ui::text(list, context_.fonts.display, view.headline.c_str(), panel.x + 56.0f, panel.y + 132.0f,
                 40.0f, kInk);

        // The tile's headline value, large, on the right of the panel.
        const float split = panel.x + 1000.0f;
        list.line(split, panel.y + 96.0f, split, panel.y + 456.0f, 1.0f,
                  kInk.with_alpha(0.10f));
        ui::text(list, context_.fonts.display, view.big.c_str(), panel.x + panel.w - 64.0f,
                 panel.y + 236.0f, 50.0f, accent, Align::right);
        ui::text(list, context_.fonts.semibold, spec.label, panel.x + panel.w - 64.0f,
                 panel.y + 282.0f, 14.0f, kFaint.with_alpha(kFaintAlpha), Align::right, 2.0f);

        list.gradient_rect_h({panel.x + 56.0f, panel.y + 162.0f, 260.0f, 3.0f}, 2.0f, accent,
                             accent.with_alpha(0.0f));

        float y = panel.y + 228.0f;
        for (const std::string &line : view.detail)
        {
            if (line.empty())
                continue;
            ui::text(list, context_.fonts.mono, line.c_str(), panel.x + 56.0f, y, 22.0f,
                     kInk.with_alpha(0.82f));
            y += 58.0f;
        }
        ui::text(list, context_.fonts.regular, "Circle closes", panel.x + 56.0f,
                 panel.y + panel.h - 46.0f, 18.0f, kFaint.with_alpha(kFaintAlpha));
    }

    app::Context &context_;
    StrataLiveStatus status_{};
    std::array<LiveText, kTileCount> live_{};
    int focus_ = kModel;
    bool detail_ = false;
    float time_ = 0.0f;
    float entered_ = 0.0f;
};

} // namespace

std::unique_ptr<app::Concept> make_strata(app::Context &context)
{
    return std::make_unique<Strata>(context);
}

} // namespace hui::concepts
