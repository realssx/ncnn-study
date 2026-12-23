// Single-model ncnn benchmark runner for nninsight.
// Uses the same embedded benchmark param data and option setup as
// Tencent/ncnn's benchmark/benchncnn.cpp (BSD-3-Clause), but runs one model at
// a time and supports timed warmup/measure windows for thermal experiments.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "benchmark.h"
#include "cpu.h"
#include "datareader.h"
#include "gpu.h"
#include "net.h"

#include "benchncnn_param_data.h"

class DataReaderFromEmpty : public ncnn::DataReader
{
public:
    virtual int scan(const char* format, void* p) const
    {
        return 0;
    }
    virtual size_t read(void* buf, size_t size) const
    {
        memset(buf, 0, size);
        return size;
    }
};

static ncnn::UnlockedPoolAllocator g_blob_pool_allocator;
static ncnn::PoolAllocator g_workspace_pool_allocator;

struct ModelInfo
{
    const char* name;
    const char* param_data;
    int w;
    int h;
    int c;
};

static const ModelInfo kModels[] = {
    {"squeezenet", squeezenet_param_data, 227, 227, 3},
    {"resnet18", resnet18_param_data, 224, 224, 3},
    {"vgg16", vgg16_param_data, 224, 224, 3},
    {"vision_transformer", vision_transformer_param_data, 384, 384, 3},
    {"yolo-fastestv2", yolo_fastestv2_param_data, 352, 352, 3},
    {"regnety_400m", regnety_400m_param_data, 224, 224, 3},
    {"resnet18_int8", resnet18_int8_param_data, 224, 224, 3},
    {"squeezenet_int8", squeezenet_int8_param_data, 227, 227, 3},
    {"blazeface", blazeface_param_data, 128, 128, 3},
};

static void print_usage()
{
    fprintf(stderr, "Usage: nninsight_runner --model NAME [--backend cpu|vulkan] [--threads N] [--warmup N] [--loops N]\n"
                    "                         [--warmup-sec S] [--measure-sec S] [--gpu N] [--powersave N]\n"
                    "Models: squeezenet resnet18 vgg16 vision_transformer yolo-fastestv2 regnety_400m resnet18_int8 squeezenet_int8 blazeface\n");
}

static bool parse_double(const char* text, double& out)
{
    char* end = 0;
    double v = strtod(text, &end);
    if (!end || *end != 0)
        return false;
    out = v;
    return true;
}

int main(int argc, char** argv)
{
    std::string model_name = "resnet18";
    std::string backend = "cpu";
    int threads = 8;
    int warmup = 8;
    int loops = 10;
    int gpu_device = 0;
    int powersave = 0;
    double warmup_sec = 0.0;
    double measure_sec = 0.0;

    for (int i = 1; i < argc; i++)
    {
        std::string key = argv[i];
        if (key == "--help" || key == "-h")
        {
            print_usage();
            return 0;
        }
        if (i + 1 >= argc)
        {
            fprintf(stderr, "missing value for %s\n", key.c_str());
            return 2;
        }
        const char* val = argv[++i];
        if (key == "--model") model_name = val;
        else if (key == "--backend") backend = val;
        else if (key == "--threads") threads = atoi(val);
        else if (key == "--warmup") warmup = atoi(val);
        else if (key == "--loops") loops = atoi(val);
        else if (key == "--gpu") gpu_device = atoi(val);
        else if (key == "--powersave") powersave = atoi(val);
        else if (key == "--warmup-sec") { if (!parse_double(val, warmup_sec)) return 2; }
        else if (key == "--measure-sec") { if (!parse_double(val, measure_sec)) return 2; }
        else { fprintf(stderr, "unknown option %s\n", key.c_str()); return 2; }
    }

    const ModelInfo* model = 0;
    for (size_t i = 0; i < sizeof(kModels) / sizeof(kModels[0]); i++)
    {
        if (model_name == kModels[i].name) { model = &kModels[i]; break; }
    }
    if (!model) { fprintf(stderr, "unknown model %s\n", model_name.c_str()); return 2; }
    if (backend != "cpu" && backend != "vulkan") { fprintf(stderr, "backend must be cpu or vulkan\n"); return 2; }
    if (threads <= 0 || warmup < 0 || loops <= 0 || warmup_sec < 0 || measure_sec < 0) { fprintf(stderr, "invalid numeric option\n"); return 2; }

    const bool use_vulkan = backend == "vulkan";
    ncnn::set_cpu_powersave(powersave);
    ncnn::set_omp_dynamic(0);
    ncnn::set_omp_num_threads(threads);

    g_blob_pool_allocator.set_size_compare_ratio(0.f);
    g_workspace_pool_allocator.set_size_compare_ratio(0.f);

#if NCNN_VULKAN
    ncnn::VulkanDevice* vkdev = 0;
    ncnn::VkBlobAllocator* blob_vkallocator = 0;
    ncnn::VkStagingAllocator* staging_vkallocator = 0;
    if (use_vulkan)
    {
        vkdev = ncnn::get_gpu_device(gpu_device);
        if (!vkdev) { fprintf(stderr, "no Vulkan device %d\n", gpu_device); return 3; }
        blob_vkallocator = new ncnn::VkBlobAllocator(vkdev);
        staging_vkallocator = new ncnn::VkStagingAllocator(vkdev);
    }
#endif

    int rc = 0;
    {
        ncnn::Net net;
        ncnn::Option opt;
        opt.lightmode = true;
        opt.num_threads = threads;
        opt.blob_allocator = &g_blob_pool_allocator;
        opt.workspace_allocator = &g_workspace_pool_allocator;
#if NCNN_VULKAN
        opt.blob_vkallocator = blob_vkallocator;
        opt.workspace_vkallocator = blob_vkallocator;
        opt.staging_vkallocator = staging_vkallocator;
        if (use_vulkan) net.set_vulkan_device(vkdev);
#endif
        opt.use_winograd_convolution = true;
        opt.use_sgemm_convolution = true;
        opt.use_int8_inference = true;
        opt.use_vulkan_compute = use_vulkan;
        opt.use_fp16_packed = true;
        opt.use_fp16_storage = true;
        opt.use_fp16_arithmetic = true;
        opt.use_int8_storage = true;
        opt.use_int8_arithmetic = true;
        opt.use_packing_layout = true;
        net.opt = opt;

        int ret = net.load_param_mem(model->param_data);
        if (ret != 0) { fprintf(stderr, "load_param_mem failed: %d\n", ret); rc = 4; goto cleanup; }
        {
            DataReaderFromEmpty dr;
            ret = net.load_model(dr);
        }
        if (ret != 0) { fprintf(stderr, "load_model failed: %d\n", ret); rc = 4; goto cleanup; }
        if (net.input_names().size() != 1 || net.output_names().empty())
        {
            fprintf(stderr, "expected one input and at least one output\n");
            rc = 4;
            goto cleanup;
        }

        ncnn::Mat input(model->w, model->h, model->c);
        input.fill(0.01f);
        const char* input_name = net.input_names()[0];
        const char* output_name = net.output_names()[0];

        auto one_forward = [&]() -> double {
            double start = ncnn::get_current_time();
            ncnn::Extractor ex = net.create_extractor();
            ex.input(input_name, input);
            ncnn::Mat out;
            int er = ex.extract(output_name, out);
            double end = ncnn::get_current_time();
            if (er != 0) return -1.0;
            return end - start;
        };

        for (int i = 0; i < warmup; i++)
        {
            if (one_forward() < 0) { fprintf(stderr, "warmup forward failed\n"); rc = 5; goto cleanup; }
        }

        std::vector<double> measured;
        if (measure_sec > 0.0)
        {
            double phase = ncnn::get_current_time();
            while ((ncnn::get_current_time() - phase) < warmup_sec * 1000.0)
            {
                if (one_forward() < 0) { fprintf(stderr, "soak forward failed\n"); rc = 5; goto cleanup; }
            }
            phase = ncnn::get_current_time();
            while (true)
            {
                double elapsed = (ncnn::get_current_time() - phase) / 1000.0;
                if (elapsed >= measure_sec) break;
                double t = one_forward();
                if (t < 0) { fprintf(stderr, "measure forward failed\n"); rc = 5; goto cleanup; }
                measured.push_back(t);
            }
        }
        else
        {
            for (int i = 0; i < loops; i++)
            {
                double t = one_forward();
                if (t < 0) { fprintf(stderr, "measure forward failed\n"); rc = 5; goto cleanup; }
                measured.push_back(t);
            }
        }

        if (measured.empty()) { fprintf(stderr, "no measured iterations\n"); rc = 5; goto cleanup; }
        double sum = 0.0, tmin = measured[0], tmax = measured[0];
        for (size_t i = 0; i < measured.size(); i++)
        {
            sum += measured[i];
            tmin = std::min(tmin, measured[i]);
            tmax = std::max(tmax, measured[i]);
        }
        double mean = sum / (double)measured.size();
        double var = 0.0;
        for (size_t i = 0; i < measured.size(); i++)
        {
            double d = measured[i] - mean;
            var += d * d;
        }
        double sd = measured.size() > 1 ? sqrt(var / (double)(measured.size() - 1)) : 0.0;
        std::vector<double> sorted = measured;
        std::sort(sorted.begin(), sorted.end());
        double p50 = sorted[sorted.size() / 2];

        printf("NSUM model=%s backend=%s threads=%d warmup=%d warmup_sec=%.1f measure_sec=%.1f count=%zu mean_ms=%.4f min_ms=%.4f max_ms=%.4f sd_ms=%.4f p50_ms=%.4f\n",
               model->name, backend.c_str(), threads, warmup, warmup_sec, measure_sec, measured.size(), mean, tmin, tmax, sd, p50);
        // Keep benchncnn-compatible summary line so existing parsers can read it.
        printf("%20s  min = %7.2f  max = %7.2f  avg = %7.2f\n", model->name, tmin, tmax, mean);
        fflush(stdout);
    }

cleanup:
#if NCNN_VULKAN
    if (use_vulkan)
    {
        delete staging_vkallocator;
        delete blob_vkallocator;
    }
#endif
    return rc;
}
