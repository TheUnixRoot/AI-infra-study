#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <input.txt> <out.i32> [add_special=0|1]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const char * text_path  = argv[2];
    const char * out_path   = argv[3];
    const bool add_special  = (argc >= 5) ? (std::atoi(argv[4]) != 0) : false;

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        std::fprintf(stderr, "failed to load vocab from %s\n", model_path);
        return 2;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::ifstream ifs(text_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "failed to open %s\n", text_path);
        return 3;
    }
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::string text(static_cast<size_t>(sz), '\0');
    if (sz > 0 && !ifs.read(&text[0], sz)) {
        std::fprintf(stderr, "failed to read %s\n", text_path);
        return 4;
    }

    int n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), nullptr, 0, add_special, true);
    if (n < 0) n = -n;
    std::vector<llama_token> tokens(static_cast<size_t>(n));
    int rc = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), tokens.data(), n, add_special, true);
    if (rc < 0) {
        std::fprintf(stderr, "llama_tokenize error %d\n", rc);
        return 5;
    }
    tokens.resize(static_cast<size_t>(rc));

    std::ofstream ofs(out_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char *>(tokens.data()), static_cast<std::streamsize>(tokens.size() * sizeof(int32_t)));
    std::printf("[ok] tokenized %zu bytes (add_special=%d) -> %zu tokens -> %s\n", text.size(), add_special ? 1 : 0, tokens.size(), out_path);

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
