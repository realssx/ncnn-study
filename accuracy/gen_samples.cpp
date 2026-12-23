// Greedy generation sample comparator for qwen3 on ncnn_llm (CPU).
#include "ncnn_llm_gpt.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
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

static std::string jesc(const std::string& s)
{
    std::string out;
    for (char c : s)
    {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if ((unsigned char)c < 0x20) out += ' ';
        else out += c;
    }
    return out;
}

static std::string trim(const std::string& s)
{
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\n' || s[a] == '\r' || s[a] == '\t')) a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\t')) b--;
    return s.substr(a, b - a);
}

int main(int argc, char** argv)
{
    std::string model_dir, prompts_path, out_json;
    int threads = 8;
    int max_new_tokens = 64;
    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        if (i + 1 >= argc) { fprintf(stderr, "missing value after %s\n", a.c_str()); return 2; }
        if (a == "--model") model_dir = argv[++i];
        else if (a == "--prompts") prompts_path = argv[++i];
        else if (a == "--out") out_json = argv[++i];
        else if (a == "--threads") threads = atoi(argv[++i]);
        else if (a == "--max-new-tokens") max_new_tokens = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (model_dir.empty() || prompts_path.empty() || out_json.empty())
    {
        fprintf(stderr, "usage: gen_samples --model DIR --prompts TXT --out JSON [--threads 8] [--max-new-tokens 64]\n");
        return 2;
    }
    std::vector<std::string> prompts;
    std::istringstream iss(read_file(prompts_path));
    std::string line;
    while (std::getline(iss, line))
    {
        if (!line.empty() && line[line.size() - 1] == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        prompts.push_back(line);
    }
    if (prompts.empty()) { fprintf(stderr, "no prompts\n"); return 2; }
    const auto t0 = std::chrono::steady_clock::now();
    ncnn_llm_gpt llm(model_dir, false, threads, 0);
    const auto t1 = std::chrono::steady_clock::now();
    struct Sample { std::string prompt, text, output; double seconds; };
    std::vector<Sample> samples;
    for (const auto& p : prompts)
    {
        const std::string text = "<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n";
        auto ctx = llm.prefill(text);
        GenerateConfig cfg;
        cfg.max_new_tokens = max_new_tokens;
        cfg.temperature = 0.0f;
        cfg.top_p = 1.0f;
        cfg.top_k = 0;
        cfg.repetition_penalty = 1.0f;
        cfg.do_sample = 0;
        std::string output;
        const auto ts = std::chrono::steady_clock::now();
        llm.generate(ctx, cfg, [&](const std::string& s) { output += s; });
        const auto te = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(te - ts).count();
        samples.push_back({p, text, trim(output), sec});
        fprintf(stdout, "PROMPT: %s\nOUTPUT: %s\nGEN_SECONDS: %.3f\n---\n", p.c_str(), trim(output).c_str(), sec);
    }
    const auto t2 = std::chrono::steady_clock::now();
    std::ostringstream body;
    body << "{\n  \"schema\": \"gen_samples_v1\",\n";
    body << "  \"model_dir\": \"" << jesc(model_dir) << "\",\n";
    body << "  \"backend\": \"cpu\",\n  \"threads\": " << threads << ",\n";
    body << "  \"decoding\": \"greedy do_sample=0, repetition_penalty=1.0, max_new_tokens=" << max_new_tokens << "\",\n";
    body << "  \"prompt_format\": \"Qwen chat template (<|im_start|>user ... assistant)\",\n";
    body << "  \"load_seconds\": " << std::chrono::duration<double>(t1 - t0).count() << ",\n";
    body << "  \"total_seconds\": " << std::chrono::duration<double>(t2 - t1).count() << ",\n";
    body << "  \"samples\": [\n";
    for (size_t i = 0; i < samples.size(); i++)
    {
        const auto& s = samples[i];
        body << "    {\"prompt\": \"" << jesc(s.prompt) << "\", \"output\": \"" << jesc(s.output) << "\", \"gen_seconds\": " << s.seconds << "}" << (i + 1 < samples.size() ? "," : "") << "\n";
    }
    body << "  ]\n}\n";
    std::ofstream ofs(out_json, std::ios::binary);
    ofs << body.str();
    return 0;
}
