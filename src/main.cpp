// llm-chat — CUDA-accelerated local LLM chat CLI built on llama.cpp.
// Tuned for NVIDIA RTX 4070 Ti SUPER (16 GB VRAM) running Qwen3-14B Q4_K_M.

#include "llama.h"

#include <chrono>
#include <clocale>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace {

void print_usage(const char * prog) {
    printf("\nusage:\n");
    printf("  %s -m model.gguf [options]\n\n", prog);
    printf("options:\n");
    printf("  -m   PATH   path to a .gguf model (required)\n");
    printf("  -c   N      context size in tokens          (default: 8192)\n");
    printf("  -ngl N      layers to offload to the GPU    (default: 99 = all)\n");
    printf("  -t   F      sampling temperature            (default: 0.8)\n");
    printf("  -sys TEXT   system prompt                   (default: none)\n");
    printf("  -n   N      max tokens per reply            (default: -1 = unlimited)\n");
    printf("  -fa  MODE   flash attention: auto|on|off    (default: auto)\n");
    printf("  -kvq        quantize KV cache to q8_0 (halves KV VRAM, forces -fa on)\n");
    printf("  --bench     run a speed benchmark and exit\n\n");
}

void enable_vt_mode() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode = 0;
    if (h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode)) {
        SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    }
#endif
}

struct Options {
    std::string model_path;
    std::string system_prompt;
    std::string flash_attn = "auto";
    int   n_ctx = 8192;
    int   n_gpu_layers = 99;
    int   n_predict = -1;
    float temperature = 0.8f;
    bool  kv_q8 = false;
    bool  bench = false;
};

bool parse_args(int argc, char ** argv, Options & opt) {
    for (int i = 1; i < argc; i++) {
        try {
            const std::string arg = argv[i];
            if (arg == "-m" && i + 1 < argc) {
                opt.model_path = argv[++i];
            } else if (arg == "-c" && i + 1 < argc) {
                opt.n_ctx = std::stoi(argv[++i]);
            } else if (arg == "-ngl" && i + 1 < argc) {
                opt.n_gpu_layers = std::stoi(argv[++i]);
            } else if (arg == "-t" && i + 1 < argc) {
                opt.temperature = std::stof(argv[++i]);
            } else if (arg == "-sys" && i + 1 < argc) {
                opt.system_prompt = argv[++i];
            } else if (arg == "-n" && i + 1 < argc) {
                opt.n_predict = std::stoi(argv[++i]);
            } else if (arg == "-fa" && i + 1 < argc) {
                opt.flash_attn = argv[++i];
                if (opt.flash_attn != "auto" && opt.flash_attn != "on" && opt.flash_attn != "off") {
                    return false;
                }
            } else if (arg == "-kvq") {
                opt.kv_q8 = true;
            } else if (arg == "--bench") {
                opt.bench = true;
            } else {
                return false;
            }
        } catch (const std::exception & e) {
            fprintf(stderr, "error: %s\n", e.what());
            return false;
        }
    }
    return !opt.model_path.empty();
}

} // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    enable_vt_mode();

    Options opt;
    if (!parse_args(argc, argv, opt)) {
        print_usage(argv[0]);
        return 1;
    }

    // only print errors
    llama_log_set([](enum ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            fprintf(stderr, "%s", text);
        }
    }, nullptr);

    ggml_backend_load_all();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = opt.n_gpu_layers;

    printf("loading model: %s (ngl=%d, ctx=%d)...\n", opt.model_path.c_str(), opt.n_gpu_layers, opt.n_ctx);
    llama_model * model = llama_model_load_from_file(opt.model_path.c_str(), model_params);
    if (!model) {
        fprintf(stderr, "error: unable to load model\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx   = opt.n_ctx;
    ctx_params.n_batch = opt.n_ctx;

    ctx_params.flash_attn_type = opt.flash_attn == "on"  ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                               : opt.flash_attn == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                                         : LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (opt.kv_q8) {
        // quantized V cache requires flash attention
        ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx_params.type_k = GGML_TYPE_Q8_0;
        ctx_params.type_v = GGML_TYPE_Q8_0;
    }

    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        fprintf(stderr, "error: failed to create the llama_context\n");
        return 1;
    }

    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_min_p(0.05f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(opt.temperature));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    // evaluate a prompt and stream the generated response
    auto generate = [&](const std::string & prompt) {
        std::string response;

        const bool is_first = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == -1;

        const int n_prompt_tokens = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), NULL, 0, is_first, true);
        std::vector<llama_token> prompt_tokens(n_prompt_tokens);
        if (llama_tokenize(vocab, prompt.c_str(), prompt.size(), prompt_tokens.data(), prompt_tokens.size(), is_first, true) < 0) {
            GGML_ABORT("failed to tokenize the prompt\n");
        }

        llama_batch batch = llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size());
        llama_token new_token_id;

        int n_generated = 0;
        const auto t_start = std::chrono::steady_clock::now();

        while (true) {
            const int n_ctx_total = llama_n_ctx(ctx);
            const int n_ctx_used  = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
            if (n_ctx_used + batch.n_tokens > n_ctx_total) {
                printf("\033[0m\n");
                fprintf(stderr, "context size exceeded — restart or raise -c\n");
                break;
            }

            if (llama_decode(ctx, batch) != 0) {
                GGML_ABORT("failed to decode\n");
            }

            new_token_id = llama_sampler_sample(smpl, ctx, -1);

            if (llama_vocab_is_eog(vocab, new_token_id)) {
                break;
            }

            char buf[256];
            const int n = llama_token_to_piece(vocab, new_token_id, buf, sizeof(buf), 0, true);
            if (n < 0) {
                GGML_ABORT("failed to convert token to piece\n");
            }
            std::string piece(buf, n);
            printf("%s", piece.c_str());
            fflush(stdout);
            response += piece;
            n_generated++;

            if (opt.n_predict > 0 && n_generated >= opt.n_predict) {
                break;
            }

            batch = llama_batch_get_one(&new_token_id, 1);
        }

        const auto t_end = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(t_end - t_start).count();
        if (n_generated > 0 && secs > 0.0) {
            printf("\n\033[90m[%d tokens in %.1fs — %.1f tok/s]\033[0m", n_generated, secs, n_generated / secs);
        }

        return response;
    };

    if (opt.bench) {
        // prompt-processing benchmark: decode a ~1K-token synthetic prompt in one batch
        std::string bench_text;
        for (int i = 0; i < 64; i++) {
            bench_text += "The quick brown fox jumps over the lazy dog while the curious cat watches from the warm windowsill. ";
        }
        const int n_pp = -llama_tokenize(vocab, bench_text.c_str(), bench_text.size(), NULL, 0, true, true);
        std::vector<llama_token> pp_tokens(n_pp);
        llama_tokenize(vocab, bench_text.c_str(), bench_text.size(), pp_tokens.data(), pp_tokens.size(), true, true);

        auto t0 = std::chrono::steady_clock::now();
        if (llama_decode(ctx, llama_batch_get_one(pp_tokens.data(), pp_tokens.size())) != 0) {
            GGML_ABORT("bench: prompt decode failed\n");
        }
        auto t1 = std::chrono::steady_clock::now();

        // text-generation benchmark: sample 128 tokens
        const int n_tg = 128;
        llama_token tok = llama_sampler_sample(smpl, ctx, -1);
        for (int i = 0; i < n_tg; i++) {
            if (llama_decode(ctx, llama_batch_get_one(&tok, 1)) != 0) {
                GGML_ABORT("bench: decode failed\n");
            }
            tok = llama_sampler_sample(smpl, ctx, -1);
        }
        auto t2 = std::chrono::steady_clock::now();

        const double pp_s = std::chrono::duration<double>(t1 - t0).count();
        const double tg_s = std::chrono::duration<double>(t2 - t1).count();
        printf("prompt processing: %5d tokens in %6.2fs -> %8.1f tok/s\n", n_pp, pp_s, n_pp / pp_s);
        printf("text generation:   %5d tokens in %6.2fs -> %8.1f tok/s\n", n_tg, tg_s, n_tg / tg_s);

        llama_sampler_free(smpl);
        llama_free(ctx);
        llama_model_free(model);
        return 0;
    }

    printf("ready. type a message (empty line to quit)\n\n");

    std::vector<llama_chat_message> messages;
    std::vector<char> formatted(llama_n_ctx(ctx));
    int prev_len = 0;

    if (!opt.system_prompt.empty()) {
        messages.push_back({"system", strdup(opt.system_prompt.c_str())});
    }

    while (true) {
        printf("\033[32m> \033[0m");
        std::string user;
        if (!std::getline(std::cin, user) || user.empty()) {
            break;
        }

        const char * tmpl = llama_model_chat_template(model, /* name */ nullptr);

        messages.push_back({"user", strdup(user.c_str())});
        int new_len = llama_chat_apply_template(tmpl, messages.data(), messages.size(), true, formatted.data(), formatted.size());
        if (new_len > (int) formatted.size()) {
            formatted.resize(new_len);
            new_len = llama_chat_apply_template(tmpl, messages.data(), messages.size(), true, formatted.data(), formatted.size());
        }
        if (new_len < 0) {
            fprintf(stderr, "failed to apply the chat template\n");
            return 1;
        }

        std::string prompt(formatted.begin() + prev_len, formatted.begin() + new_len);

        printf("\033[33m");
        std::string response = generate(prompt);
        printf("\n\033[0m");

        messages.push_back({"assistant", strdup(response.c_str())});
        prev_len = llama_chat_apply_template(tmpl, messages.data(), messages.size(), false, nullptr, 0);
        if (prev_len < 0) {
            fprintf(stderr, "failed to apply the chat template\n");
            return 1;
        }
    }

    for (auto & msg : messages) {
        free(const_cast<char *>(msg.content));
    }
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);

    return 0;
}
