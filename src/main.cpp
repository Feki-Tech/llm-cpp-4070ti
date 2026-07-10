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
    printf("  -md  PATH   draft model for speculative decoding (same tokenizer family)\n");
    printf("  -nd  N      draft tokens per verification step   (default: 8)\n");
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
    std::string draft_path;
    std::string system_prompt;
    std::string flash_attn = "auto";
    int   n_ctx = 8192;
    int   n_gpu_layers = 99;
    int   n_predict = -1;
    int   n_draft = 8;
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
            } else if (arg == "-md" && i + 1 < argc) {
                opt.draft_path = argv[++i];
            } else if (arg == "-nd" && i + 1 < argc) {
                opt.n_draft = std::stoi(argv[++i]);
                if (opt.n_draft < 1 || opt.n_draft > 32) {
                    return false;
                }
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

    // optional draft model for speculative decoding
    llama_model   * model_draft = nullptr;
    llama_context * ctx_draft   = nullptr;
    llama_sampler * smpl_draft  = nullptr;
    if (!opt.draft_path.empty()) {
        llama_model_params draft_mparams = llama_model_default_params();
        draft_mparams.n_gpu_layers = opt.n_gpu_layers;

        printf("loading draft model: %s (K=%d)...\n", opt.draft_path.c_str(), opt.n_draft);
        model_draft = llama_model_load_from_file(opt.draft_path.c_str(), draft_mparams);
        if (!model_draft) {
            fprintf(stderr, "error: unable to load draft model\n");
            return 1;
        }
        const llama_vocab * vocab_draft = llama_model_get_vocab(model_draft);
        if (llama_vocab_n_tokens(vocab_draft) != llama_vocab_n_tokens(vocab)) {
            fprintf(stderr, "error: draft model vocab differs from main model (%d vs %d tokens); use a model from the same family\n",
                    llama_vocab_n_tokens(vocab_draft), llama_vocab_n_tokens(vocab));
            return 1;
        }

        llama_context_params draft_cparams = llama_context_default_params();
        draft_cparams.n_ctx   = opt.n_ctx;
        draft_cparams.n_batch = opt.n_ctx;

        ctx_draft = llama_init_from_model(model_draft, draft_cparams);
        if (!ctx_draft) {
            fprintf(stderr, "error: failed to create the draft llama_context\n");
            return 1;
        }

        smpl_draft = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(smpl_draft, llama_sampler_init_greedy());
    }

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

    // speculative decoding: the draft model proposes K tokens greedily, the main
    // model verifies them in a single batch. Every emitted token is sampled from
    // the main model, so output quality is unchanged.
    auto generate_spec = [&](const std::string & prompt) {
        std::string response;

        llama_memory_t mem_main  = llama_get_memory(ctx);
        llama_memory_t mem_draft = llama_get_memory(ctx_draft);

        const bool is_first = llama_memory_seq_pos_max(mem_main, 0) == -1;

        const int n_prompt_tokens = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), NULL, 0, is_first, true);
        std::vector<llama_token> prompt_tokens(n_prompt_tokens);
        if (llama_tokenize(vocab, prompt.c_str(), prompt.size(), prompt_tokens.data(), prompt_tokens.size(), is_first, true) < 0) {
            GGML_ABORT("failed to tokenize the prompt\n");
        }

        // decode the prompt on both models so their memories stay aligned
        if (llama_decode(ctx, llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size())) != 0) {
            GGML_ABORT("failed to decode prompt (main)\n");
        }
        if (llama_decode(ctx_draft, llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size())) != 0) {
            GGML_ABORT("failed to decode prompt (draft)\n");
        }

        int n_generated = 0, n_drafted = 0, n_accepted = 0;
        const auto t_start = std::chrono::steady_clock::now();

        auto emit = [&](llama_token t) {
            char buf[256];
            const int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true);
            if (n < 0) {
                GGML_ABORT("failed to convert token to piece\n");
            }
            std::string piece(buf, n);
            printf("%s", piece.c_str());
            fflush(stdout);
            response += piece;
            n_generated++;
        };

        // first token comes straight from the main model's prompt logits
        llama_token tok = llama_sampler_sample(smpl, ctx, -1);
        bool finished = llama_vocab_is_eog(vocab, tok);
        if (!finished) {
            emit(tok);
            finished = opt.n_predict > 0 && n_generated >= opt.n_predict;
        }

        const int K = opt.n_draft;
        llama_batch vbatch = llama_batch_init(K + 1, 0, 1);
        std::vector<llama_token> draft(K);

        while (!finished) {
            const int n_ctx_total = llama_n_ctx(ctx);
            const int pos0 = llama_memory_seq_pos_max(mem_main, 0) + 1;
            if (pos0 + K + 1 > n_ctx_total) {
                printf("\033[0m\n");
                fprintf(stderr, "context size exceeded — restart or raise -c\n");
                break;
            }

            // 1) draft K tokens greedily with the small model
            llama_token d = tok;
            for (int k = 0; k < K; k++) {
                if (llama_decode(ctx_draft, llama_batch_get_one(&d, 1)) != 0) {
                    GGML_ABORT("failed to decode (draft)\n");
                }
                d = llama_sampler_sample(smpl_draft, ctx_draft, -1);
                draft[k] = d;
            }
            // keep the draft memory one step ahead so any accepted prefix stays valid
            if (llama_decode(ctx_draft, llama_batch_get_one(&d, 1)) != 0) {
                GGML_ABORT("failed to decode (draft)\n");
            }
            n_drafted += K;

            // 2) verify with the main model in one batch: [tok, draft_0 .. draft_{K-1}]
            vbatch.n_tokens = K + 1;
            vbatch.token[0] = tok;
            for (int k = 0; k < K; k++) {
                vbatch.token[k + 1] = draft[k];
            }
            for (int i = 0; i <= K; i++) {
                vbatch.pos[i]       = pos0 + i;
                vbatch.n_seq_id[i]  = 1;
                vbatch.seq_id[i][0] = 0;
                vbatch.logits[i]    = true;
            }
            if (llama_decode(ctx, vbatch) != 0) {
                GGML_ABORT("failed to decode (verify)\n");
            }

            // 3) accept the longest prefix where the main model samples the same tokens
            int keep = 1; // `tok` at pos0 is already confirmed
            for (int i = 0; i <= K; i++) {
                const llama_token sampled = llama_sampler_sample(smpl, ctx, i);
                if (llama_vocab_is_eog(vocab, sampled)) {
                    finished = true;
                    break;
                }
                if (i < K && sampled == draft[i]) {
                    emit(sampled);
                    keep++;
                    n_accepted++;
                    if (opt.n_predict > 0 && n_generated >= opt.n_predict) {
                        finished = true;
                        break;
                    }
                    continue;
                }
                // mismatch (or all drafts accepted): take the main model's token
                emit(sampled);
                tok = sampled;
                finished = opt.n_predict > 0 && n_generated >= opt.n_predict;
                break;
            }

            // 4) roll back speculative entries that were not accepted
            llama_memory_seq_rm(mem_main,  0, pos0 + keep, -1);
            llama_memory_seq_rm(mem_draft, 0, pos0 + keep, -1);
        }

        llama_batch_free(vbatch);

        const auto t_end = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(t_end - t_start).count();
        if (n_generated > 0 && secs > 0.0) {
            printf("\n\033[90m[%d tokens in %.1fs — %.1f tok/s, draft acceptance %.0f%%]\033[0m",
                   n_generated, secs, n_generated / secs,
                   n_drafted > 0 ? 100.0 * n_accepted / n_drafted : 0.0);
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
        std::string response = ctx_draft ? generate_spec(prompt) : generate(prompt);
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
    if (smpl_draft) {
        llama_sampler_free(smpl_draft);
    }
    if (ctx_draft) {
        llama_free(ctx_draft);
    }
    if (model_draft) {
        llama_model_free(model_draft);
    }
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);

    return 0;
}
