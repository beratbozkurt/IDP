#include <onnxruntime_c_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <ctype.h>
#include <unistd.h>
#include <sched.h>
#include <errno.h>

// NNAPI provider (Android Neural Networks API)
// Link with libonnxruntime_providers_nnapi.so if available
extern "C" OrtStatus* OrtSessionOptionsAppendExecutionProvider_Nnapi(
    OrtSessionOptions* options, uint32_t nnapi_flags);


// Simple structure for model parameters
typedef struct {
    char op_name[32];
    int width, height, cin, cout;
    int inFeat, outFeat;
    int is_fc;  // 1 if FC layer (2D input), 0 if conv (4D input)
} ModelParams;

static long long boot_ms_now() {
    struct timespec ts;
    clock_gettime(CLOCK_BOOTTIME, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

// Parse model dimensions from filename
ModelParams parseFilename(const char* filename) {
    ModelParams params = {0};
    params.is_fc = 0;
    char jai_op[24] = {0};
    int custom_hw = 0;
    int custom_k = 0;
    int custom_p = 0;
    int custom_s = 0;
    
    // Try FC pattern: fc_inFeat64_outFeat32_zi_f.onnx
    if (sscanf(filename, "%31[^_]_inFeat%d_outFeat%d",
               params.op_name, &params.inFeat, &params.outFeat) == 3) {
        params.is_fc = 1;
        params.cin = 1;
        params.cout = 1;
        params.width = params.inFeat;
        params.height = 1;
        return params;
    }

    // Try JPEG-AI conv-style pattern: jai_conv_w32_h32_i64_o128_...
    if (sscanf(filename, "jai_%23[^_]_w%d_h%d_i%d_o%d",
               jai_op, &params.width, &params.height,
               &params.cin, &params.cout) == 5) {
        snprintf(params.op_name, sizeof(params.op_name), "jai_%s", jai_op);
        return params;
    }

    // Try JPEG-AI activation pattern: jai_r_w64_h64_i256_o_...
    if (sscanf(filename, "jai_%23[^_]_w%d_h%d_i%d_o_",
               jai_op, &params.width, &params.height, &params.cin) == 4) {
        snprintf(params.op_name, sizeof(params.op_name), "jai_%s", jai_op);
        params.cout = params.cin;
        return params;
    }

    // Try pixel shuffle pattern: ps_w32_h32_i144_r4.onnx
    int upscale = 0;
    if (sscanf(filename, "ps_w%d_h%d_i%d_r%d",
               &params.width, &params.height, &params.cin, &upscale) == 4) {
        strcpy(params.op_name, "ps");
        params.cout = (upscale > 0) ? params.cin / (upscale * upscale) : params.cin;
        return params;
    }

    // Try NCHW -> NHWC permute pattern: p_nchw_nhwc_h64_c128.onnx
    if (sscanf(filename, "p_nchw_nhwc_h%d_c%d",
               &params.height, &params.cin) == 2) {
        strcpy(params.op_name, "p_nchw_nhwc");
        params.width = params.height;
        params.cout = params.cin;
        return params;
    }

    // Try custom conv pattern: conv2d_cin128_hw128_k1_cout16_p0_s4.onnx
    if (sscanf(filename, "%31[^_]_cin%d_hw%d_k%d_cout%d_p%d_s%d",
               params.op_name, &params.cin, &custom_hw, &custom_k,
               &params.cout, &custom_p, &custom_s) == 7) {
        params.width = custom_hw;
        params.height = custom_hw;
        return params;
    }
    
    // Try full pattern: conv_w64_h64_cin16_cout128_zi_f.onnx
    if (sscanf(filename, "%31[^_]_w%d_h%d_cin%d_cout%d", 
               params.op_name, &params.width, &params.height, 
               &params.cin, &params.cout) == 5) {
        return params;
    }
    
    // Try without cout number: add_w128_h128_cin1_cout_zi_t.onnx
    if (sscanf(filename, "%31[^_]_w%d_h%d_cin%d_cout", 
               params.op_name, &params.width, &params.height, 
               &params.cin) == 4) {
        params.cout = params.cin;  // Output same as input for add operations
        return params;
    }
    
    // Default fallback
    strcpy(params.op_name, "unknown");
    params.width = params.height = 224;
    params.cin = params.cout = 64;
    return params;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        printf("Usage: model.onnx [--nnapi] [--warmup N] [--silence N] [--benchmark N] [--cpu-cluster CLUSTER]\n");
        printf("       --nnapi          Use NNAPI execution provider (Android Neural Networks API)\n");
        printf("       --warmup N       Warmup duration in seconds (default: 6)\n");
        printf("       --silence N      Silent period in seconds (default: 6)\n");
        printf("       --benchmark N    Benchmark duration in seconds (default: 48)\n");
        printf("       --cpu-cluster C  Pin to CPU cluster: little, mid, big, or all (default: all)\n");
        return 1;
    }
    
    // Parse command-line flags
    int use_nnapi = 0;
    int warmup_secs = 6;
    int silence_secs = 6;
    int benchmark_secs = 48;
    const char* model_arg = NULL;
    const char* cpu_cluster = "all";
    
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--nnapi") == 0) {
            use_nnapi = 1;
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup_secs = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--silence") == 0 && i + 1 < argc) {
            silence_secs = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--benchmark") == 0 && i + 1 < argc) {
            benchmark_secs = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--cpu-cluster") == 0 && i + 1 < argc) {
            cpu_cluster = argv[++i];
        } else if (model_arg == NULL) {
            model_arg = argv[i];
        }
    }
    
    if (model_arg == NULL) {
        printf("ERROR: No model file specified\n");
        return 1;
    }
    
    int total_secs = warmup_secs + silence_secs + benchmark_secs;

    // Pin CPU affinity to a specific cluster to prevent thread migration
    // Pixel 9 (Tensor G4): little=0-3, mid=4-6, big=7
    if (strcmp(cpu_cluster, "all") != 0) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        if (strcmp(cpu_cluster, "little") == 0) {
            for (int c = 0; c <= 3; c++) CPU_SET(c, &cpuset);
        } else if (strcmp(cpu_cluster, "mid") == 0) {
            for (int c = 4; c <= 6; c++) CPU_SET(c, &cpuset);
        } else if (strcmp(cpu_cluster, "big") == 0) {
            CPU_SET(7, &cpuset);
        } else {
            printf("WARNING: Unknown CPU cluster '%s', using all cores\n", cpu_cluster);
            goto skip_affinity;
        }
        if (sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) == 0) {
            printf("CPU affinity: pinned to %s cores\n", cpu_cluster);
        } else {
            printf("WARNING: sched_setaffinity failed (errno=%d), running on all cores\n", errno);
        }
    }
    skip_affinity:
    printf("CPU cluster: %s\n", cpu_cluster);

    // Parse model info from filename
    const char* filename = strrchr(model_arg, '/');
    filename = filename ? filename + 1 : model_arg;
    ModelParams params = parseFilename(filename);
    
    printf("==== ONNX MODEL BENCHMARK ====\n");
    printf("Model: %s\n", filename);
    printf("Provider: %s\n", use_nnapi ? "NNAPI" : "CPU");
    printf("Operation: %s, Dimensions: %dx%dx%d->%d\n", 
           params.op_name, params.cin, params.height, params.width, params.cout);
    printf("Execution: %ds warmup + %ds silent + %ds benchmark = %ds total\n",
           warmup_secs, silence_secs, benchmark_secs, total_secs);
    printf("\n");
    
    // Initialize ONNX Runtime
    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    
    OrtEnv* env;
    OrtStatus* status = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "benchmark", &env);
    if (status != NULL) {
        printf("ERROR: Failed to create ONNX environment\n");
        return 1;
    }
    
    OrtSessionOptions* opts;
    status = api->CreateSessionOptions(&opts);
    if (status != NULL) {
        printf("ERROR: Failed to create session options\n");
        api->ReleaseEnv(env);
        return 1;
    }
    
    // Register NNAPI provider if requested
    if (use_nnapi) {
        printf("Registering NNAPI execution provider...\n");
        status = OrtSessionOptionsAppendExecutionProvider_Nnapi(opts, 0);
        if (status != NULL) {
            const char* msg = api->GetErrorMessage(status);
            printf("WARNING: NNAPI registration failed: %s\n", msg);
            printf("Falling back to CPU.\n");
            api->ReleaseStatus(status);
            status = NULL;
        } else {
            printf("NNAPI registered successfully.\n");
        }
    }
    
    // Load model
    OrtSession* session;
    status = api->CreateSession(env, model_arg, opts, &session);
    if (status != NULL) {
        printf("ERROR: Failed to load model %s\n", argv[1]);
        api->ReleaseSessionOptions(opts);
        api->ReleaseEnv(env);
        return 1;
    }
    
    // Setup input tensor
    int64_t input_shape[8];
    size_t input_size;
    size_t input_ndims;
    size_t input_count = 0;
    OrtTypeInfo* input_type_info = NULL;
    const OrtTensorTypeAndShapeInfo* input_tensor_info = NULL;

    status = api->SessionGetInputCount(session, &input_count);
    if (status != NULL) {
        printf("ERROR: Failed to get input count\n");
        api->ReleaseStatus(status);
        api->ReleaseSession(session);
        api->ReleaseSessionOptions(opts);
        api->ReleaseEnv(env);
        return 1;
    }

    status = api->SessionGetInputTypeInfo(session, 0, &input_type_info);
    if (status == NULL) {
        status = api->CastTypeInfoToTensorInfo(input_type_info, &input_tensor_info);
    }

    if (status == NULL) {
        status = api->GetDimensionsCount(input_tensor_info, &input_ndims);
    }

    if (status == NULL && input_ndims > 0 && input_ndims <= 8) {
        status = api->GetDimensions(input_tensor_info, input_shape, input_ndims);
    }

    if (status != NULL) {
        if (input_type_info) api->ReleaseTypeInfo(input_type_info);
        printf("WARNING: Failed to query model input shape, falling back to filename-derived shape\n");
        input_ndims = 0;
        status = NULL;
    } else if (input_type_info) {
        api->ReleaseTypeInfo(input_type_info);
        input_type_info = NULL;
    }
    
    if (input_ndims == 0 && params.is_fc) {
        // FC layer: 2D input [1, inFeat]
        input_shape[0] = 1;
        input_shape[1] = params.inFeat;
        input_size = params.inFeat;
        input_ndims = 2;
        printf("Operation: %s (FC), Dimensions: %d->%d\n",
               params.op_name, params.inFeat, params.outFeat);
    } else if (input_ndims == 0) {
        // Conv / elementwise: 4D input [1, cin, H, W]
        input_shape[0] = 1;
        input_shape[1] = params.cin;
        input_shape[2] = params.height;
        input_shape[3] = params.width;
        input_size = params.cin * params.height * params.width;
        input_ndims = 4;
    } else {
        input_size = 1;
        for (size_t i = 0; i < input_ndims; i++) {
            if (input_shape[i] <= 0) {
                printf("ERROR: Dynamic input shape is not supported in benchmark runner\n");
                api->ReleaseSession(session);
                api->ReleaseSessionOptions(opts);
                api->ReleaseEnv(env);
                return 1;
            }
            input_size *= (size_t)input_shape[i];
        }
        printf("Model input rank: %zu\n", input_ndims);
    }
    
    float* input_data = (float*)malloc(input_size * sizeof(float));
    
    // Initialize input data based on model specification
    // not the input, model zi_f
    if (strstr(filename, "zi_f")) {
        // Zero initialized models - use zeros
        memset(input_data, 0, input_size * sizeof(float));
        printf("Input: Zero initialized (zi_f)\n");
    } else {
        // Other models - use random data
        for (size_t i = 0; i < input_size; i++) {
            input_data[i] = 0.1f + 0.8f * ((float)rand() / (float)RAND_MAX);
        }
        printf("Input: Random initialized\n");
    }
    
    OrtMemoryInfo* mem_info;
    status = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info);
    if (status != NULL) {
        printf("ERROR: Failed to create memory info\n");
        free(input_data);
        api->ReleaseSession(session);
        api->ReleaseSessionOptions(opts);
        api->ReleaseEnv(env);
        return 1;
    }
    
    OrtValue* input_tensor;
    status = api->CreateTensorWithDataAsOrtValue(mem_info, input_data, 
                                       input_size * sizeof(float),
                                       input_shape, input_ndims,
                                       ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                       &input_tensor);
    if (status != NULL) {
        printf("ERROR: Failed to create input tensor\n");
        free(input_data);
        api->ReleaseMemoryInfo(mem_info);
        api->ReleaseSession(session);
        api->ReleaseSessionOptions(opts);
        api->ReleaseEnv(env);
        return 1;
    }
    
    // Create second input tensor (for operations like Add that need 2 inputs)
    OrtValue* input_tensor2 = NULL;
    float* input_data2 = NULL;
    size_t num_inputs = 1;
    
    // Check if model has multiple inputs
    if (status == NULL && input_count > 1) {
        input_data2 = (float*)malloc(input_size * sizeof(float));
        memcpy(input_data2, input_data, input_size * sizeof(float));
        
        status = api->CreateTensorWithDataAsOrtValue(mem_info, input_data2,
                                           input_size * sizeof(float),
                                           input_shape, input_ndims,
                                           ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                           &input_tensor2);
        if (status == NULL) {
            num_inputs = 2;
            printf("Using 2 input tensors (for Add/Mul operations)\n");
        }
    }
    
    // Get output info
    OrtAllocator* allocator;
    status = api->GetAllocatorWithDefaultOptions(&allocator);
    if (status != NULL) {
        printf("ERROR: Failed to get allocator\n");
        api->ReleaseValue(input_tensor);
        api->ReleaseMemoryInfo(mem_info);
        free(input_data);
        api->ReleaseSession(session);
        api->ReleaseSessionOptions(opts);
        api->ReleaseEnv(env);
        return 1;
    }
    
    char* output_name;
    status = api->SessionGetOutputName(session, 0, allocator, &output_name);
    if (status != NULL) {
        printf("ERROR: Failed to get output name\n");
        api->ReleaseValue(input_tensor);
        api->ReleaseMemoryInfo(mem_info);
        free(input_data);
        api->ReleaseSession(session);
        api->ReleaseSessionOptions(opts);
        api->ReleaseEnv(env);
        return 1;
    }
    
    char* input_name;
    status = api->SessionGetInputName(session, 0, allocator, &input_name);
    if (status != NULL) {
        printf("ERROR: Failed to get input name\n");
        allocator->Free(allocator, output_name);
        api->ReleaseValue(input_tensor);
        api->ReleaseMemoryInfo(mem_info);
        free(input_data);
        api->ReleaseSession(session);
        api->ReleaseSessionOptions(opts);
        api->ReleaseEnv(env);
        return 1;
    }
    
    // Get second input name if exists
    char* input_name2 = NULL;
    if (num_inputs > 1) {
        status = api->SessionGetInputName(session, 1, allocator, &input_name2);
    }
    
    const char* input_names[2];
    OrtValue* input_tensors[2];
    input_names[0] = input_name;
    input_tensors[0] = input_tensor;
    if (num_inputs > 1) {
        input_names[1] = input_name2;
        input_tensors[1] = input_tensor2;
    }
    
    printf("Starting execution...\n");
    
    // Time-based execution with configurable durations
    time_t start_time = time(NULL);
    int total_inferences = 0;
    int benchmark_inferences = 0;
        
        printf("Phase 1: Warmup (%d seconds)...\n", warmup_secs);
        long long warmup_start_ms = boot_ms_now();
        while (boot_ms_now() - warmup_start_ms < (long long)warmup_secs * 1000) {
            OrtValue* output = NULL;
            status = api->Run(session, NULL, input_names, input_tensors, num_inputs, 
                    &output_name, 1, &output);
            if (status != NULL) {
                const char* error_msg = api->GetErrorMessage(status);
                printf("ERROR: Failed during warmup: %s\n", error_msg);
                api->ReleaseStatus(status);
                if (output) api->ReleaseValue(output);
                break;
            }
            if (output) api->ReleaseValue(output);
            total_inferences++;
        }
        
        printf("Phase 2: Silent period (%d seconds)...\n", silence_secs);
        if (silence_secs > 0) {
            sleep(silence_secs);
        }
        
        printf("Phase 3: Benchmark (%d seconds)...\n", benchmark_secs);
        long long benchmark_phase_start_ms = boot_ms_now();

        // Record CLOCK_BOOTTIME at measurement start (same clock as Perfetto)
        long long meas_start_boot_ms = benchmark_phase_start_ms;
        
        while (boot_ms_now() - benchmark_phase_start_ms < (long long)benchmark_secs * 1000) {
            OrtValue* output = NULL;
            status = api->Run(session, NULL, input_names, input_tensors, num_inputs, 
                    &output_name, 1, &output);
            
            if (status != NULL) {
                const char* error_msg = api->GetErrorMessage(status);
                printf("ERROR: Failed during benchmark: %s\n", error_msg);
                api->ReleaseStatus(status);
                if (output) api->ReleaseValue(output);
                break;
            }
            if (output) api->ReleaseValue(output);
            benchmark_inferences++;
            total_inferences++;
        }
        
        // Record CLOCK_BOOTTIME at measurement end
        long long meas_end_boot_ms = boot_ms_now();

        // Use real elapsed time for benchmark statistics. CPU process time
        // (clock()) is misleading for NNAPI because most work is offloaded.
        double benchmark_time = (double)(meas_end_boot_ms - meas_start_boot_ms) / 1000.0;
        double avg_time = benchmark_inferences > 0 ? benchmark_time / benchmark_inferences : 0.0;
        double throughput = benchmark_time > 0.0 ? benchmark_inferences / benchmark_time : 0.0;
        
        printf("\n");
        printf("==== EXECUTION RESULTS ====\n");
        printf("MEAS_START_BOOT_MS: %lld\n", meas_start_boot_ms);
        printf("MEAS_END_BOOT_MS: %lld\n", meas_end_boot_ms);
        printf("Total execution time: %ld seconds\n", time(NULL) - start_time);
        printf("Total inferences: %d\n", total_inferences);
        printf("Benchmark inferences: %d (%d seconds)\n", benchmark_inferences, benchmark_secs);
        printf("Average per inference: %.6f seconds\n", avg_time);
        printf("Throughput: %.1f inferences/second\n", throughput);
        
        // Estimate operations for convolution
        long long ops = 0;
        if (strstr(params.op_name, "conv")) {
            ops = (long long)params.height * params.width * 9 * params.cin * params.cout;
            printf("Estimated GOPS: %.1f\n", (ops * throughput) / 1e9);
        }
    printf("\n");
    
    printf("==== MEASUREMENT COMPLETE ====\n");
    printf("Benchmark completed successfully.\n");
    
    // Cleanup
    free(input_data);
    allocator->Free(allocator, output_name);
    api->ReleaseValue(input_tensor);
    api->ReleaseMemoryInfo(mem_info);
    api->ReleaseSession(session);
    api->ReleaseSessionOptions(opts);
    api->ReleaseEnv(env);
    
    return 0;
}
