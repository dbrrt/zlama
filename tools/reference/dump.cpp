// Writes reference data for `zlama verify`. The format is described in
// specs/001-qwen3-cpu-inference/contracts/reference-data.md.
//
//   dump <model> <prompts.jsonl> <header json> <threads> <output tokens> [<id,id,...>]

#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static const int top_k = 16;
static const int batch_size = 512;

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
    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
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
        params.n_ctx = count + max_output;
        params.n_batch = batch_size;
        params.n_ubatch = batch_size;
        params.n_threads = threads;
        params.n_threads_batch = threads;
        // zlama computes attention in the plain way, so the reference must not use another one.
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        llama_context * ctx = llama_init_from_model(model, params);
        if (!ctx) fail("cannot create a context");
        llama_batch_ext * batch = llama_batch_ext_init(ctx);

        llama_pos position = 0;
        auto process = [&](const llama_token * t, int n) {
            llama_batch_ext_clear(batch);
            for (int i = 0; i < n; i++, position++) {
                const int index = llama_batch_ext_add_token(batch, 0, t[i]);
                if (index < 0) fail("cannot add a token");
                llama_batch_ext_set_pos(batch, index, &position);
            }
            llama_batch_ext_set_output_logits(batch, n - 1, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) fail("processing failed");
        };
        for (int at = 0; at < count; at += batch_size) {
            process(tokens.data() + at, std::min(batch_size, count - at));
        }

        json output = json::array();
        json top = json::array();
        std::vector<int> order(vocab_size);
        for (int i = 0; i < max_output; i++) {
            const float * scores = llama_get_logits_ith(ctx, -1);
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
            const llama_token next = order[0];
            output.push_back(next);
            if (llama_vocab_is_eog(vocab, next)) break;
            if (i + 1 < max_output) process(&next, 1);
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
