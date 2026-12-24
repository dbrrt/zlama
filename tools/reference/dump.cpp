// Writes reference data for `zlama verify`. The format is described in
// specs/001-qwen3-cpu-inference/contracts/reference-data.md.
//
//   dump <model> <prompts.jsonl> <header json> <threads> <output tokens> [<id,id,...>]
//
// If a prompt already has output tokens, they are followed instead of the tool's own choices. This
// shows how much llama.cpp differs from itself when it calculates in another way:
//   DUMP_PLAIN=1  does not repack the weights
//   DUMP_FLASH=1  uses the combined attention operation
//   DUMP_GPU=1    calculates on the GPU, if llama.cpp was built for one (Metal on a Mac)
//   DUMP_CACHE=q8_0  keeps keys and values in Q8_0. llama.cpp needs DUMP_FLASH=1 for this
//   DUMP_BATCH=n  processes batches of n tokens instead of 512
// Tokens that are known in advance are processed in batches too, which saves most of the time.

#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static const int top_k = 16;
static int batch_size = 512;

[[noreturn]] static void fail(const std::string & message) {
    fprintf(stderr, "error: %s\n", message.c_str());
    exit(1);
}

int main(int argc, char ** argv) {
    if (argc != 6 && argc != 7) {
        fail("usage: dump <model> <prompts.jsonl> <header json> <threads> <output tokens> [<ids>]");
    }
    const int threads = std::stoi(argv[4]);
    const int max_output = std::stoi(argv[5]);
    const std::string only = argc == 7 ? "," + std::string(argv[6]) + "," : "";

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
    }, nullptr);
    const bool plain = getenv("DUMP_PLAIN");
    const bool flash = getenv("DUMP_FLASH");
    if (getenv("DUMP_BATCH")) batch_size = std::stoi(getenv("DUMP_BATCH"));
    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = getenv("DUMP_GPU") ? -1 : 0;
    model_params.use_extra_bufts = !plain;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) fail("cannot load the model");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int vocab_size = llama_vocab_n_tokens(vocab);

    char name[256] = "";
    llama_model_meta_val_str(model, "general.name", name, sizeof(name));
    json header = json::parse(argv[3]);
    header["model_name"] = name;
    header["top_k"] = top_k;
    printf("%s\n", header.dump().c_str());

    std::ifstream prompts(argv[2]);
    if (!prompts) fail("cannot read the prompts");
    std::string line;
    while (std::getline(prompts, line)) {
        if (line.empty()) continue;
        json entry = json::parse(line);
        if (!entry.contains("id")) continue; // the header of a reference file
        const std::string id = entry["id"];
        if (!only.empty() && only.find("," + id + ",") == std::string::npos) continue;
        const std::string text = entry["text"];
        const bool special = entry["parse_special"];

        const int count = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, true, special);
        if (count <= 0) fail("prompt " + id + " has no tokens");
        std::vector<llama_token> tokens(count);
        llama_tokenize(vocab, text.data(), text.size(), tokens.data(), count, true, special);

        // A new context for each prompt, so that nothing carries over.
        llama_context_params params = llama_context_default_params();
        params.n_ctx = count + std::max<int>(max_output, entry.contains("output_tokens") ? entry["output_tokens"].size() : 0);
        params.n_batch = batch_size;
        params.n_ubatch = batch_size;
        params.n_threads = threads;
        params.n_threads_batch = threads;
        // By default, attention is calculated in the same steps as in zlama.
        params.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        const char * cache = getenv("DUMP_CACHE");
        if (cache) {
            if (std::string(cache) != "q8_0") fail("DUMP_CACHE must be q8_0");
            params.type_k = params.type_v = GGML_TYPE_Q8_0;
        }
        llama_context * ctx = llama_init_from_model(model, params);
        if (!ctx) fail("cannot create a context");
        llama_batch_ext * batch = llama_batch_ext_init(ctx);

        llama_pos position = 0;
        auto process = [&](const llama_token * t, int n, bool every) {
            llama_batch_ext_clear(batch);
            for (int i = 0; i < n; i++, position++) {
                const int index = llama_batch_ext_add_token(batch, 0, t[i]);
                if (index < 0) fail("cannot add a token");
                llama_batch_ext_set_pos(batch, index, &position);
            }
            for (int i = every ? 0 : n - 1; i < n; i++) llama_batch_ext_set_output_logits(batch, i, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) fail("processing failed");
        };
        for (int at = 0; at < count; at += batch_size) {
            process(tokens.data() + at, std::min(batch_size, count - at), false);
        }

        std::vector<llama_token> given;
        if (entry.contains("output_tokens")) given = entry["output_tokens"].get<std::vector<llama_token>>();
        const int positions = given.empty() ? max_output : given.size();
        json output = json::array();
        json top = json::array();
        std::vector<int> order(vocab_size);
        // The index in the last batch of the scores to read next, and the number of tokens in it.
        int index = -1;
        int processed = 0;
        for (int i = 0; i < positions; i++) {
            const float * scores = llama_get_logits_ith(ctx, index);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
                return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
            });
            json best = json::array();
            for (int k = 0; k < top_k; k++) {
                char number[32];
                snprintf(number, sizeof(number), "%.5f", scores[order[k]]);
                best.push_back({ order[k], std::stod(number) });
            }
            top.push_back(best);
            const llama_token next = given.empty() ? order[0] : given[i];
            output.push_back(next);
            if (llama_vocab_is_eog(vocab, next)) break;
            if (i + 1 == positions) break;
            if (++index >= processed) {
                processed = given.empty() ? 1 : std::min(batch_size, positions - 1 - i);
                process(given.empty() ? &next : &given[i], processed, true);
                index = 0;
            }
        }

        entry["prompt_tokens"] = tokens;
        entry["output_tokens"] = output;
        entry["top"] = top;
        printf("%s\n", entry.dump().c_str());
        fflush(stdout);
        fprintf(stderr, "%s: %d prompt tokens, %zu output tokens\n", id.c_str(), count, output.size());
        llama_batch_ext_free(batch);
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
}
