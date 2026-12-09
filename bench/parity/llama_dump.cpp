// Runs one batch of fixed token ids through llama.cpp and writes every graph tensor whose name matches
// --dump-filter (full data, as float32) plus the logits of every position, for a layer-by-layer comparison with
// the HF reference (bench/parity/hf_ref.py). Built by bench/parity/build_llama_dump.sh against a llama.cpp tree.
//
//   llama-dump -m model.gguf --tokens ids.i32 --dump-dir out/ [--dump-filter REGEX] -c 2048 -b 2048 -ub 2048 -t 12
//
// Each tensor goes to <dump-dir>/<name>.f32 with a 32-byte header (4 x int64: values per token, tokens, 1, 1) and
// its rows in token order across micro-batches; logits go to logits.f32 as [n_tokens][n_vocab].
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <clocale>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <regex>
#include <map>
#include <string>
#include <vector>

struct dump_state {
    std::string dir;
    std::regex filter;
    // a prompt split into micro-batches (-ub < tokens) calls back once per micro-batch: rows are appended
    std::map<std::string, std::vector<float>> data;
    std::map<std::string, int64_t> per_token;
    std::vector<uint8_t> buf;
};

static void write_f32(const std::string & path, const int64_t ne[4], const float * data, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        return;
    }
    fwrite(ne, sizeof(int64_t), 4, f);
    fwrite(data, sizeof(float), n, f);
    fclose(f);
}

static bool dump_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (dump_state *) user_data;
    const std::string name = ggml_get_name(t);
    const bool want = std::regex_match(name, st->filter);
    if (ask) {
        return want;
    }
    if (!want) {
        return true;
    }
    const size_t n = ggml_nelements(t);
    std::vector<float> out(n);
    const size_t nb = ggml_nbytes(t);
    st->buf.resize(nb);
    ggml_backend_tensor_get(t, st->buf.data(), 0, nb);
    // walk by strides so views and permutes come out in logical [ne3][ne2][ne1][ne0] order
    size_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
    for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
        const size_t off = i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
        const uint8_t * p = st->buf.data() + off;
        float v;
        switch (t->type) {
            case GGML_TYPE_F32:  memcpy(&v, p, 4); break;
            case GGML_TYPE_F16:  v = ggml_fp16_to_fp32(*(const ggml_fp16_t *) p); break;
            case GGML_TYPE_BF16: v = ggml_bf16_to_fp32(*(const ggml_bf16_t *) p); break;
            case GGML_TYPE_I32:  v = (float) *(const int32_t *) p; break;
            default:
                fprintf(stderr, "skip %s: type %s\n", name.c_str(), ggml_type_name(t->type));
                return true;
        }
        out[k++] = v;
    }
    // the token axis is the last one longer than 1
    int tok_dim = 0;
    for (int d = 0; d < 4; ++d) {
        if (t->ne[d] > 1) {
            tok_dim = d;
        }
    }
    st->per_token[name] = (int64_t) n / t->ne[tok_dim];
    auto & acc = st->data[name];
    acc.insert(acc.end(), out.begin(), out.end());
    return true;
}

static std::string take_arg(std::vector<char *> & args, const char * key, const char * def) {
    for (size_t i = 1; i + 1 < args.size(); ++i) {
        if (strcmp(args[i], key) == 0) {
            std::string v = args[i + 1];
            args.erase(args.begin() + i, args.begin() + i + 2);
            return v;
        }
    }
    return def;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    std::vector<char *> args(argv, argv + argc);
    const std::string tok_path = take_arg(args, "--tokens", "");
    dump_state st;
    st.dir = take_arg(args, "--dump-dir", "dump");
    st.filter = std::regex(take_arg(args, "--dump-filter", "^(hc_init|l_last-[0-9]+|result_norm)$"));
    if (tok_path.empty()) {
        fprintf(stderr, "--tokens FILE (int32 ids) is required\n");
        return 1;
    }
    std::vector<llama_token> tokens;
    {
        std::ifstream f(tok_path, std::ios::binary);
        int32_t v;
        while (f.read((char *) &v, 4)) {
            tokens.push_back(v);
        }
    }
    common_params params;
    common_init();
    int nargc = (int) args.size();
    if (!common_params_parse(nargc, args.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();
    params.cb_eval = dump_cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;
    auto init = common_init_from_params(params);
    llama_context * ctx = init->context();
    const llama_model * model = init->model();
    if (!ctx) {
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    common_batch batch(ctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.add(tokens[i], (llama_pos) i, 0, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        fprintf(stderr, "decode failed\n");
        return 1;
    }
    std::vector<float> logits((size_t) tokens.size() * n_vocab);
    for (size_t i = 0; i < tokens.size(); ++i) {
        memcpy(logits.data() + i * n_vocab, llama_get_logits_ith(ctx, (int) i), sizeof(float) * n_vocab);
    }
    const int64_t ne[4] = {n_vocab, (int64_t) tokens.size(), 1, 1};
    write_f32(st.dir + "/logits.f32", ne, logits.data(), logits.size());
    for (auto & [name, acc] : st.data) {
        const int64_t row = st.per_token[name];
        const int64_t tne[4] = {row, (int64_t) acc.size() / row, 1, 1};
        write_f32(st.dir + "/" + name + ".f32", tne, acc.data(), acc.size());
    }
    fprintf(stderr, "dumped %zu tensors + logits for %zu tokens to %s\n", st.data.size(), tokens.size(), st.dir.c_str());
    llama_backend_free();
    return 0;
}
