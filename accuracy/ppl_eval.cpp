// PPL evaluator for qwen3 on ncnn_llm (CPU, no Python/PyTorch dependency).
// Build: see accuracy/README.md (links local ncnn_llm clone f2f29e4 + ncnn).
#include "ncnn_llm_gpt.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string read_file(const std::string& path)
{
    std::ifstream ifs(path, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string s = oss.str();
    if (s.size() >= 3 && (unsigned char)s[0] == 0xEF && (unsigned char)s[1] == 0xBB && (unsigned char)s[2] == 0xBF)
        s = s.substr(3);
    return s;
}

static void json_escape(std::string& out, const std::string& s)
{
    for (char c : s)
    {
        if (c == '\\' || c == '"') { out += '\\'; out += c; }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out += c;
    }
}

int main(int argc, char** argv)
{
    std::string model_dir, corpus_path, out_json;
    int threads = 8;
    int seq_len = 512;
    int max_tokens = 0;
    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        if (i + 1 >= argc) { fprintf(stderr, "missing value after %s\n", a.c_str()); return 2; }
        if (a == "--model") model_dir = argv[++i];
        else if (a == "--corpus") corpus_path = argv[++i];
        else if (a == "--out") out_json = argv[++i];
        else if (a == "--threads") threads = atoi(argv[++i]);
        else if (a == "--seq-len") seq_len = atoi(argv[++i]);
        else if (a == "--max-tokens") max_tokens = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (model_dir.empty() || corpus_path.empty() || out_json.empty() || seq_len < 2)
    {
        fprintf(stderr, "usage: ppl_eval --model DIR --corpus TXT --out JSON [--threads 8] [--seq-len 512] [--max-tokens N]\n");
        return 2;
    }
    const std::string text = read_file(corpus_path);
    if (text.empty()) { fprintf(stderr, "empty corpus\n"); return 2; }

    const auto t0 = std::chrono::steady_clock::now();
    ncnn_llm_gpt llm(model_dir, false, threads, 0);
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<int> ids = llm.encode_raw_text(text);
    if (max_tokens > 0 && (int)ids.size() > max_tokens) ids.resize(max_tokens);
    const int total_tokens = (int)ids.size();
    if (total_tokens < 2) { fprintf(stderr, "corpus tokenized to fewer than 2 tokens\n"); return 3; }

    double nll_sum = 0.0;
    long long predicted_tokens = 0;
    std::vector<double> window_ppl;
    int first_token_id = ids[0];
    for (int start = 0; start < total_tokens; start += seq_len)
    {
        int L = std::min(seq_len, total_tokens - start);
        if (L < 2) break;
        std::vector<int> part(ids.begin() + start, ids.begin() + start + L);
        ncnn::Mat logits = llm.forward_logits_all(part);
        if (logits.dims != 2 || logits.w < 2 || logits.h != L)
        {
            fprintf(stderr, "unexpected logits shape dims=%d w=%d h=%d (expected w=vocab,h=%d)\n", logits.dims, logits.w, logits.h, L);
            return 4;
        }
        double w_nll = 0.0;
        const int vocab = logits.w;
        for (int i = 0; i < L - 1; i++)
        {
            const float* row = logits.row(i);
            int target = part[i + 1];
            if (target < 0 || target >= vocab) { fprintf(stderr, "target id out of vocab: %d\n", target); return 4; }
            float mx = row[0];
            for (int j = 1; j < vocab; j++) if (row[j] > mx) mx = row[j];
            double sum = 0.0;
            for (int j = 0; j < vocab; j++) sum += std::exp((double)row[j] - (double)mx);
            double logprob = ((double)row[target] - (double)mx) - std::log(sum);
            w_nll += -logprob;
        }
        double w_ppl = std::exp(w_nll / (double)(L - 1));
        window_ppl.push_back(w_ppl);
        nll_sum += w_nll;
        predicted_tokens += L - 1;
        fprintf(stderr, "[ppl] window %d len=%d predicted=%d window_ppl=%.5f\n", (int)window_ppl.size() - 1, L, L - 1, w_ppl);
    }
    const auto t2 = std::chrono::steady_clock::now();
    if (predicted_tokens <= 0) { fprintf(stderr, "no predicted tokens\n"); return 5; }
    const double ppl = std::exp(nll_sum / (double)predicted_tokens);
    const double load_s = std::chrono::duration<double>(t1 - t0).count();
    const double eval_s = std::chrono::duration<double>(t2 - t1).count();

    std::string body;
    std::string esc_model, esc_corpus;
    json_escape(esc_model, model_dir);
    json_escape(esc_corpus, corpus_path);
    body += "{\n";
    body += "  \"schema\": \"ppl_eval_v1\",\n";
    body += "  \"model_dir\": \"" + esc_model + "\",\n";
    body += "  \"corpus\": \"" + esc_corpus + "\",\n";
    body += "  \"backend\": \"cpu\",\n";
    body += "  \"threads\": " + std::to_string(threads) + ",\n";
    body += "  \"seq_len\": " + std::to_string(seq_len) + ",\n";
    body += "  \"total_tokens\": " + std::to_string(total_tokens) + ",\n";
    body += "  \"windows\": " + std::to_string((int)window_ppl.size()) + ",\n";
    body += "  \"predicted_tokens\": " + std::to_string(predicted_tokens) + ",\n";
    body += "  \"nll_sum\": " + std::to_string(nll_sum) + ",\n";
    body += "  \"ppl\": " + std::to_string(ppl) + ",\n";
    body += "  \"first_token_id\": " + std::to_string(first_token_id) + ",\n";
    body += "  \"window_ppl\": [";
    for (size_t i = 0; i < window_ppl.size(); i++) { if (i) body += ", "; body += std::to_string(window_ppl[i]); }
    body += "],\n";
    body += "  \"load_seconds\": " + std::to_string(load_s) + ",\n";
    body += "  \"eval_seconds\": " + std::to_string(eval_s) + "\n";
    body += "}\n";
    std::ofstream ofs(out_json, std::ios::binary);
    ofs << body;
    ofs.close();
    printf("PPL %.6f predicted_tokens %lld windows %zu total_tokens %d eval_seconds %.3f\n", ppl, predicted_tokens, window_ppl.size(), total_tokens, eval_s);
    return 0;
}
