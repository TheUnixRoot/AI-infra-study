#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <tokens.i32> <out.f32> [n_tokens]\n", argv[0]);
        return 1;
    }
    std::ifstream ifs(argv[2], std::ios::binary | std::ios::ate);
    if (!ifs) { std::fprintf(stderr, "failed to open %s\n", argv[2]); return 3; }
    size_t n_all = static_cast<size_t>(ifs.tellg()) / sizeof(int32_t);
    ifs.seekg(0, std::ios::beg);
    std::vector<llama_token> toks(n_all);
    ifs.read(reinterpret_cast<char *>(toks.data()), n_all * sizeof(int32_t));
    const int32_t n = (argc >= 5) ? std::atoi(argv[4]) : (int32_t) n_all;
    if (n <= 0 || (size_t) n > n_all) { std::fprintf(stderr, "bad n_tokens %d (file has %zu)\n", n, n_all); return 4; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "failed to load model\n"); return 2; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n; cp.n_batch = n; cp.n_ubatch = n;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "failed to create context\n"); return 5; }

    llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        b.token[i] = toks[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
    }
    if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "llama_decode failed\n"); return 6; }

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::ofstream ofs(argv[3], std::ios::binary);
    for (int i = 0; i < n; ++i) {
        ofs.write(reinterpret_cast<const char *>(llama_get_logits_ith(ctx, i)), (std::streamsize) n_vocab * sizeof(float));
    }
    std::printf("[ok] n_tokens=%d n_vocab=%d -> %s\n", n, n_vocab, argv[3]);

    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
