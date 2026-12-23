// Multiple-choice continuation-likelihood task evaluator for qwen3 on ncnn_llm (CPU).
#include "ncnn_llm_gpt.h"
#include <algorithm>
#include <chrono>
#include <cmath>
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

static std::vector<std::string> split_tabs(const std::string& line)
{
    std::vector<std::string> out;
    std::string cur;
    for (char c : line)
    {
        if (c == '\t') { out.push_back(cur); cur.clear(); }
        else if (c != '\r') cur += c;
    }
    out.push_back(cur);
    return out;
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
        else out += c;
    }
    return out;
}

struct OptionScore { double avg_nll; double sum_nll; int target_tokens; };

int main(int argc, char** argv)
{
    std::string model_dir, tasks_path, out_json;
    int threads = 8;
    int max_questions = 0;
    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        if (i + 1 >= argc) { fprintf(stderr, "missing value after %s\n", a.c_str()); return 2; }
        if (a == "--model") model_dir = argv[++i];
        else if (a == "--tasks") tasks_path = argv[++i];
        else if (a == "--out") out_json = argv[++i];
        else if (a == "--threads") threads = atoi(argv[++i]);
        else if (a == "--max-questions") max_questions = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (model_dir.empty() || tasks_path.empty() || out_json.empty())
    {
        fprintf(stderr, "usage: task_eval --model DIR --tasks TSV --out JSON [--threads 8] [--max-questions N]\n");
        return 2;
    }
    std::vector<std::vector<std::string>> rows;
    std::istringstream iss(read_file(tasks_path));
    std::string line;
    bool first = true;
    while (std::getline(iss, line))
    {
        auto cols = split_tabs(line);
        if (first) { first = false; if (!cols.empty() && cols[0] == "id") continue; }
        if (cols.size() != 7) { fprintf(stderr, "bad TSV row: expected 7 columns, got %zu\n", cols.size()); return 2; }
        rows.push_back(cols);
    }
    if (max_questions > 0 && (int)rows.size() > max_questions) rows.resize(max_questions);
    if (rows.empty()) { fprintf(stderr, "no task rows\n"); return 2; }

    const auto t0 = std::chrono::steady_clock::now();
    ncnn_llm_gpt llm(model_dir, false, threads, 0);
    const auto t1 = std::chrono::steady_clock::now();

    struct Result { std::string id; int correct_index; int predicted_index; bool correct; std::vector<double> avg_nlls; std::vector<int> target_counts; };
    std::vector<Result> results;
    for (const auto& r : rows)
    {
        const std::string id = r[0];
        const std::string prompt = r[1];
        int correct_index = atoi(r[6].c_str());
        if (correct_index < 0 || correct_index > 3) { fprintf(stderr, "bad correct_index for %s\n", id.c_str()); return 2; }
        std::vector<int> prompt_ids = llm.encode_raw_text(prompt);
        Result result;
        result.id = id;
        result.correct_index = correct_index;
        result.predicted_index = -1;
        result.correct = false;
        double best = 1e300;
        for (int o = 0; o < 4; o++)
        {
            const std::string full_text = prompt + r[2 + o];
            std::vector<int> full_ids = llm.encode_raw_text(full_text);
            int k = 0;
            while (k < (int)prompt_ids.size() && k < (int)full_ids.size() && prompt_ids[k] == full_ids[k]) k++;
            int start = std::max(k, 1);
            ncnn::Mat logits = llm.forward_logits_all(full_ids);
            if (logits.dims != 2 || logits.w < 2 || logits.h != (int)full_ids.size())
            {
                fprintf(stderr, "unexpected logits shape for %s option %d: dims=%d w=%d h=%d L=%zu\n", id.c_str(), o, logits.dims, logits.w, logits.h, full_ids.size());
                return 4;
            }
            const int vocab = logits.w;
            double nll = 0.0;
            for (int t = start; t < (int)full_ids.size(); t++)
            {
                const float* row = logits.row(t - 1);
                int target = full_ids[t];
                if (target < 0 || target >= vocab) { fprintf(stderr, "target out of vocab\n"); return 4; }
                float mx = row[0];
                for (int j = 1; j < vocab; j++) if (row[j] > mx) mx = row[j];
                double sum = 0.0;
                for (int j = 0; j < vocab; j++) sum += std::exp((double)row[j] - (double)mx);
                nll += -(((double)row[target] - (double)mx) - std::log(sum));
            }
            int cnt = (int)full_ids.size() - start;
            if (cnt < 1) { fprintf(stderr, "no target tokens for %s option %d\n", id.c_str(), o); return 4; }
            double avg = nll / (double)cnt;
            result.avg_nlls.push_back(avg);
            result.target_counts.push_back(cnt);
            if (avg < best) { best = avg; result.predicted_index = o; }
        }
        result.correct = (result.predicted_index == correct_index);
        results.push_back(result);
        fprintf(stdout, "%s predicted=%c correct=%c avg_nll=[%.4f,%.4f,%.4f,%.4f]\n", id.c_str(), 'A' + result.predicted_index, 'A' + correct_index, result.avg_nlls[0], result.avg_nlls[1], result.avg_nlls[2], result.avg_nlls[3]);
    }
    const auto t2 = std::chrono::steady_clock::now();
    int correct = 0;
    for (const auto& r : results) if (r.correct) correct++;
    double accuracy = (double)correct / (double)results.size();
    double load_s = std::chrono::duration<double>(t1 - t0).count();
    double eval_s = std::chrono::duration<double>(t2 - t1).count();

    std::ostringstream body;
    body.precision(10);
    body << "{\n";
    body << "  \"schema\": \"task_eval_v1\",\n";
    body << "  \"model_dir\": \"" << jesc(model_dir) << "\",\n";
    body << "  \"tasks\": \"" << jesc(tasks_path) << "\",\n";
    body << "  \"backend\": \"cpu\",\n";
    body << "  \"threads\": " << threads << ",\n";
    body << "  \"metric\": \"multiple_choice_continuation_avg_nll\",\n";
    body << "  \"total\": " << results.size() << ",\n";
    body << "  \"correct\": " << correct << ",\n";
    body << "  \"accuracy\": " << accuracy << ",\n";
    body << "  \"load_seconds\": " << load_s << ",\n";
    body << "  \"eval_seconds\": " << eval_s << ",\n";
    body << "  \"per_task\": [\n";
    for (size_t i = 0; i < results.size(); i++)
    {
        const auto& r = results[i];
        body << "    {\"id\": \"" << jesc(r.id) << "\", \"correct\": " << (r.correct ? "true" : "false")
             << ", \"correct_index\": " << r.correct_index << ", \"predicted_index\": " << r.predicted_index
             << ", \"avg_nll\": [";
        for (int j = 0; j < 4; j++) { if (j) body << ", "; body << r.avg_nlls[j]; }
        body << "], \"target_tokens\": [";
        for (int j = 0; j < 4; j++) { if (j) body << ", "; body << r.target_counts[j]; }
        body << "]}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    body << "  ]\n}\n";
    std::ofstream ofs(out_json, std::ios::binary);
    ofs << body.str();
    ofs.close();
    printf("ACCURACY %d/%zu = %.4f (%.2f%%) eval_seconds %.3f\n", correct, results.size(), accuracy, accuracy * 100.0, eval_s);
    return 0;
}
