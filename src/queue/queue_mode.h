// ---------------------------------------------------------------------------
// Queue mode
// The production trainer: residency planning, arenas, per-batch forward
// and backward, optimizer, checkpoints, calibration and export.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once


/**
 * ============================================================================
 * SECTION 9: REAL-MODEL LAYA JUDGE QUEUE MODE (v1.4)
 *   --weights <safetensors> --rtok <v2> [--val-rtok <v2>] --out <dir>
 *   [--epochs N] [--lr F] [--batch-tokens T] [--ckpt-every N] [--keep-last N]
 *   [--resume <head ckpt>]
 * Frozen real encoder (GGUF Q8_0) + trainable DecisionModel head port
 * (2x TransformerEncoderLayer + type_emb + marker scorer), variable-K CE,
 * rolling head checkpoints, end-of-training temperature fit + RLAgent export.
 * ============================================================================
 */

inline int run_laya_queue_mode(TrainerCLIOptions& cli) {
    using namespace laya_queue;
    std::cout << "========================================================================\n";
    std::cout << " v1.4 LAYA JUDGE QUEUE MODE (real frozen encoder + trainable head)\n";
    std::cout << "========================================================================\n";
    if (cli.rtok_path.empty() || cli.weights_path.empty()) {
        std::cerr << "[queue] --rtok and --weights are required\n";
        return 2;
    }
    // ---- Execution mode: ZERO-STREAM DEFAULT ---------------------------------
    // All queue kernels run in strict program order on the legacy stream —
    // the head-arena diet's aliased slice views (W0/W1/W2/gG) rely on that
    // order. Streaming transfers are BLOCKING hipMemcpy from the packed
    // per-layer pinned slab: one memcpy per layer instead of seven
    // per-tensor copies. No streams, no events, no fences — nothing new is
    // allocated, so nothing new can crash.
    //
    // Dual-stream prefetch is OPT-IN (TRAINER_ASYNC_STREAM=1) because, under
    // ROCm 10.1.0 / HIP 7.16.0, any hipStreamCreateWithFlags in this binary
    // is a startup lottery: ROCr zeroes an internal object with ALIGNED YMM
    // stores (vmovdqa) on a 16-byte-aligned heap chunk, so roughly half of
    // the invocations die at the first stream creation regardless of
    // env/argv padding, while a binary that never creates a stream is
    // stable and hits the same fault instruction in hipMemcpy instead. A
    // 500 ms sleep between the two creates produced both queues and a full
    // encode once — evidence of a lazy background allocation race upstream,
    // not a fix. Make it the default again after an AMD fix. Details:
    // docs/stability-rocm.md.
    // Legacy knob TRAINER_SYNC_STREAM=1 is accepted as a no-op (its
    // semantics ARE the default path).
    const bool async_stream = getenv("TRAINER_ASYNC_STREAM") != nullptr;
    if (getenv("TRAINER_SYNC_STREAM") != nullptr)
        std::cout << "[queue] note: legacy sync semantics are the default since v1.5.4.2"
                     " (TRAINER_ASYNC_STREAM=1 opts into dual-stream prefetch)\n";
    hipStream_t compute_stream = 0, copy_stream = 0;  // 0 works as null on HIP ptr type and the int stub
    hipEvent_t ev_h2d_done[2] = {0, 0}, ev_comp_done[2] = {0, 0}, ev_upload = 0;
    if (async_stream) {
        // OPT-IN, upstream-defect gated: read docs/stability-rocm.md before
        // enabling on ROCm 10.1.0 (~50% startup segfault observed there).
        if (hipStreamCreateWithFlags(&compute_stream, hipStreamNonBlocking) != hipSuccess ||
            hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking) != hipSuccess) {
            (void)hipGetLastError();
            std::cerr << "[queue] stream create failed (known ROCm 10.1.0 defect, see docs/stability-rocm.md)\n";
            return 2;
        }
        std::cout << "[queue] TRAINER_ASYNC_STREAM=1: dual-stream prefetch (opt-in, ~50% startup-crash under ROCm 10.1.0)\n";
        for (int i = 0; i < 2; ++i) {
            if (hipEventCreateWithFlags(&ev_h2d_done[i], hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&ev_comp_done[i], hipEventDisableTiming) != hipSuccess) {
                std::cerr << "[queue] event create failed\n";
                return 2;
            }
        }
        if (hipEventCreateWithFlags(&ev_upload, hipEventDisableTiming) != hipSuccess) {
            std::cerr << "[queue] upload-fence event create failed\n";
            return 2;
        }
    } else {
        std::cout << "[queue] streaming mode: LEGACY-SERIAL (zero streams, packed per-layer"
                     " sync transfers; TRAINER_ASYNC_STREAM=1 for dual-stream prefetch)\n";
    }
    const bool q_async = async_stream;
#define QLAUNCH(kernel, grid, block, ...) \
    do { if (q_async) HIP_LAUNCH_S(kernel, compute_stream, grid, block, __VA_ARGS__); \
         else HIP_LAUNCH(kernel, grid, block, __VA_ARGS__); } while (0)
#define QMEMCPY(dst, src, bytes, kind) \
    (q_async ? hipMemcpyAsync((dst), (src), (bytes), (kind), compute_stream) \
             : hipMemcpy((dst), (src), (bytes), (kind)))

    ServedModelDescription model_desc;
    if (!model_desc.load_from_file(cli.desc_path.c_str())) { std::cerr << "[queue] desc load failed\n"; return 2; }
    const int num_layers = model_desc.num_layers;
    const int D = model_desc.d_model, H_q = model_desc.num_q_heads, H_kv = model_desc.num_kv_heads;
    const int Dh = D / H_q, D_kv = H_kv * Dh, M_ffn = model_desc.ffn_hidden_dim;
    const int nb_D = D / 32, nb_M = M_ffn / 32;
    // ---- v1.5.2 Phase A/B: residency plan + VRAM-budgeted BT ----------------
    {
        struct rlimit rl{};
        if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY)
            std::cout << "[queue] RLIMIT_MEMLOCK soft limit: " << rl.rlim_cur << " bytes\n";
    }
#if defined(__HIPCC__)
    {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) == hipSuccess &&
            std::strncmp(prop.gcnArchName, "gfx1030", 7) != 0 &&
            getenv("TRAINER_ALLOW_ANY_GPU") == nullptr) {
            std::cerr << "[queue] expected gfx1030 (RX 6800), got agent '" << prop.gcnArchName
                      << "'. Set HIP_VISIBLE_DEVICES=0 or TRAINER_ALLOW_ANY_GPU=1 to override.\n";
            return 2;
        }
    }
#endif
    size_t free_b = 0, total_b = 0;
    hipMemGetInfo(&free_b, &total_b);
    auto mbytes = [](size_t blocks, FrozenWeightDtype dt) {
        return blocks * (dt == FROZEN_Q8_0 ? sizeof(block_q8_0) : sizeof(block_q4_0));
    };
    size_t bQ = size_t(D) * nb_D, bK = size_t(D_kv) * nb_D, bV = size_t(D_kv) * nb_D;
    size_t bO = size_t(D) * nb_D, bG = size_t(M_ffn) * nb_D, bU = size_t(M_ffn) * nb_D;
    size_t bDown = size_t(D) * nb_M;
    // v1.5.2 (Q2c): slab layout = per-tensor align256 offsets; a layer's
    // stride is the SUM of its aligned tensors (aligning only the layer sum
    // let the last tensor bleed into the next layer's first tensor).
    auto a256 = [](size_t x) { return (x + size_t(255)) & ~size_t(255); };
    const size_t lq = a256(mbytes(bQ, model_desc.w_q_dtype));
    const size_t lk = a256(mbytes(bK, model_desc.w_k_dtype));
    const size_t lv = a256(mbytes(bV, model_desc.w_v_dtype));
    const size_t lo = a256(mbytes(bO, model_desc.w_o_dtype));
    const size_t lg = a256(mbytes(bG, model_desc.w_gate_dtype));
    const size_t lu = a256(mbytes(bU, model_desc.w_up_dtype));
    const size_t ld = a256(mbytes(bDown, model_desc.w_down_dtype));
    size_t layer_bytes = lq + lk + lv + lo + lg + lu + ld;
    size_t B_weights = size_t(num_layers) * layer_bytes;
    size_t B_guard = std::max(size_t(1536) << 20, total_b / 10);
    size_t B_param_opt = size_t(256) << 20;  // LoRA + head + AdamW m/v reserve
    // v1.5.3 (Q3): parametric per-token arena costs in bytes/token. ENC_TOK
    // mirrors the enc_arena slice table (7*D + 3*D_kv + 3*M_ffn fp32 slices,
    // emn/ers fp32 + cu/ids int, and the Q8_1 copies at the TRUE block size);
    // HEAD_TOK mirrors the post-diet head_arena table (23 full-D fp32
    // slices + 11 fp32/2 int BT-sized + 3*H_q MHA stats). The
    // arena ctors below consume these constants, and Arena::check() trips on
    // drift, so budget math and layout cannot diverge.
    // v1.5.4 fix: the Q8_1 factor is sizeof(block_q8_1)/32 per element (40 B
    // block = fp32 d + fp32 s + 32 int8), NOT the 36/32 the v1.5.3 formula
    // assumed. Drift = 0.125*(D+M_ffn) B/tok: tiny_bitdiff survived only via
    // the 1 MiB ctor slack (56 B/tok * 16384 = 917 KiB), but the green-model
    // dims (D=256,M=512 -> 96 B/tok) overflowed enc_arena by 512 KiB
    // (Arena::check exit 3 — first surfaced by the Phase C GPU queue bit-diff).
    const size_t ENC_TOK = 4 * (7 * size_t(D) + 3 * size_t(D_kv) + 3 * size_t(M_ffn))
                         + 8 + 8 + ((size_t(D) + size_t(M_ffn)) / 32) * sizeof(block_q8_1);
    const size_t HEAD_TOK = 4 * (23 * size_t(D) + 13) + 4 * 3 * size_t(H_q);
    const size_t C_tok = ENC_TOK + HEAD_TOK, C_meta = 64;
    const size_t BT_cap = size_t(cli.batch_tokens_cap > 0 ? cli.batch_tokens_cap : 32768);
    // v1.5.3 (Q2b — deferred v1.5.2 gap): resident-first decision. Stream only
    // when the full frozen set plus a floor-sized arena cannot coexist in VRAM
    // alongside params/AdamW and the desktop guard (previously: whichever mode
    // allowed the bigger BT won, pushing borderline configs onto PCIe).
    const size_t BT_floor = size_t(cli.batch_tokens > 0 ? cli.batch_tokens : 4096);
    bool is_resident = B_weights + C_tok * BT_floor <= free_b - B_guard - B_param_opt;
    // v1.5.2: test knob — exercise the Q2(b) streaming fallback without a
    // VRAM-emptying second process.
    if (getenv("TRAINER_FORCE_STREAMING") != nullptr || cli.force_streaming) is_resident = false;
    // v1.5.3 (Q3): exact BT auto-size. B_vram_weights = full frozen set
    // (resident) or the double staging slab (streaming). Q4: auto-sizing
    // saturates at 16384; BT_cap is reachable only via explicit --batch-tokens.
    size_t B_vram_weights = is_resident ? B_weights : 2 * layer_bytes;
    size_t BT_raw = (free_b > B_guard + B_param_opt + B_vram_weights)
                  ? (free_b - B_guard - B_param_opt - B_vram_weights) / (C_tok + C_meta) : 0;
    const size_t BT_soft = 16384;  // Q4 default physical ceiling in resident mode
    size_t chosen_bt = std::min(BT_cap, std::max(BT_floor,
                       std::min(BT_soft, (BT_raw / 256) * 256)));
    const int BT = int(chosen_bt);
    std::cout << "[queue] residency: " << (is_resident ? "RESIDENT (weights in VRAM)" : "STREAMING (weights in host RAM)")
              << " | weights " << (B_weights >> 20) << " MiB | guard " << (B_guard >> 20)
              << " MiB | free " << (free_b >> 20) << " MiB | BT=" << BT
              << " (floor " << BT_floor << ", cap " << BT_cap << ")\n";
    std::cout << "[queue] arena cost/tok: enc " << ENC_TOK << " B + head " << HEAD_TOK
              << " B = " << C_tok << " B (head pre-diet was 153600 B)\n";

    std::vector<LayerScheduleType> layer_sched = model_desc.get_parsed_schedule();
    std::cout << "[queue] " << model_desc.model_name << " L=" << num_layers << " D=" << D
              << " lr=" << cli.lr << " epochs=" << cli.epochs << " batch_tokens=" << BT << "\n";

    // ---- real encoder weights --------------------------------------------------
    std::vector<StTensorInfo> tensors;
    uint64_t data_base = 0;
    std::ifstream wf(cli.weights_path, std::ios::binary);
    if (!wf || !parse_safetensors_header(cli.weights_path.c_str(), tensors, data_base)) {
        std::cerr << "[queue] weights unreadable: " << cli.weights_path << "\n";
        return 2;
    }
    auto find_tensor = [&](const std::string& n) -> const StTensorInfo* {
        for (auto& t : tensors) if (t.name == n) return &t;
        return nullptr;
    };
    std::vector<HostGGUFLayerWeights> host_layers(num_layers);
    std::vector<std::vector<float>> host_attn_norm(num_layers), host_ffn_norm(num_layers);
    std::vector<float> tmpf;
    auto load_fp32 = [&](const std::string& n, std::vector<float>& dst) {
        const StTensorInfo* t = find_tensor(n);
        if (!t || !read_st_tensor_fp32(wf, data_base, *t, dst)) {
            std::cerr << "[queue] missing tensor: " << n << "\n";
            exit(2);
        }
    };
    for (int l = 0; l < num_layers; ++l) {
        std::string pre = "encoder.layers." + std::to_string(l) + ".";
        std::vector<float> wqkv, wo, wi, womlp;
        load_fp32(pre + "attn.Wqkv.weight", wqkv);
        load_fp32(pre + "attn.Wo.weight", wo);
        load_fp32(pre + "mlp.Wi.weight", wi);
        load_fp32(pre + "mlp.Wo.weight", womlp);
        std::vector<float> wq(size_t(D) * D), wk(size_t(D_kv) * D), wv(size_t(D_kv) * D);
        std::vector<float> wg(size_t(M_ffn) * D), wu(size_t(M_ffn) * D);
        std::memcpy(wq.data(), wqkv.data(), wq.size() * 4);
        for (int r = 0; r < D_kv; ++r) for (int c = 0; c < D; ++c) {
            wk[size_t(r) * D + c] = wqkv[size_t(D + r) * D + c];
            // v1.5.1 FIX: V rows start at D + D_kv (not 2*D — that assumed
            // D_kv == D and read out of bounds for GQA models with D_kv < D,
            // producing garbage V weights → NaN training).
            wv[size_t(r) * D + c] = wqkv[size_t(D + D_kv + r) * D + c];
        }
        std::memcpy(wg.data(), wi.data(), wg.size() * 4);                    // act(input) part
        std::memcpy(wu.data(), wi.data() + size_t(M_ffn) * D, wu.size() * 4); // gate part
        host_layers[l].w_q.init_from_fp32(wq.data(), D, D, model_desc.w_q_dtype);
        host_layers[l].w_k.init_from_fp32(wk.data(), D_kv, D, model_desc.w_k_dtype);
        host_layers[l].w_v.init_from_fp32(wv.data(), D_kv, D, model_desc.w_v_dtype);
        host_layers[l].w_o.init_from_fp32(wo.data(), D, D, model_desc.w_o_dtype);
        host_layers[l].w_gate.init_from_fp32(wg.data(), M_ffn, D, model_desc.w_gate_dtype);
        host_layers[l].w_up.init_from_fp32(wu.data(), M_ffn, D, model_desc.w_up_dtype);
        host_layers[l].w_down.init_from_fp32(womlp.data(), D, M_ffn, model_desc.w_down_dtype);
        // layer 0 has no norms in the ModernBERT export (Identity) — skip LN there
        if (const StTensorInfo* t = find_tensor(pre + "attn_norm.weight"))
            read_st_tensor_fp32(wf, data_base, *t, host_attn_norm[l]);
        if (const StTensorInfo* t = find_tensor(pre + "mlp_norm.weight"))
            read_st_tensor_fp32(wf, data_base, *t, host_ffn_norm[l]);
    }
    std::vector<float> emb_host, emb_norm_w, final_norm_w, temperature_ref;
    load_fp32("encoder.embeddings.tok_embeddings.weight", emb_host);
    load_fp32("encoder.embeddings.norm.weight", emb_norm_w);
    load_fp32("encoder.final_norm.weight", final_norm_w);
    if (const StTensorInfo* t = find_tensor("temperature")) read_st_tensor_fp32(wf, data_base, *t, temperature_ref);
    std::cout << "[queue] real encoder loaded (" << tensors.size() << " tensors)\n";

    // v1.5: no resident embedding table — token rows are gathered on the host
    // (pinned stage) and only the batch's rows cross PCIe
    if (BT <= 0) {
        std::cerr << "[queue] --batch-tokens must be > 0 (got " << BT << ")\n";
        return 2;
    }
    float* emb_stage = nullptr;
    if (hipHostMalloc(&emb_stage, size_t(BT) * D * 4, hipHostMallocDefault) != hipSuccess) {
        std::cerr << "[v1.5] pinned emb stage alloc failed\n";
        exit(3);
    }
    // v1.5.2 (Q10): pinned source for EVERY per-batch H2D. The uploads are
    // synchronous (hipMemcpy), so one staging buffer is reused sequentially
    // for ids/cu_seqlens/tqt/mpos without any in-flight-DMA overlap.
    int* meta_stage = nullptr;
    if (hipHostMalloc(&meta_stage, (size_t(BT) + 2) * sizeof(int), hipHostMallocDefault) != hipSuccess) {
        std::cerr << "[v1.5.2] pinned meta stage alloc failed\n";
        exit(3);
    }
    GpuBuf<float> d_emb_norm(D), d_final_norm(D);
    hipMemcpy(d_emb_norm.data, emb_norm_w.data(), 4 * D, hipMemcpyHostToDevice);
    hipMemcpy(d_final_norm.data, final_norm_w.data(), 4 * D, hipMemcpyHostToDevice);
    std::vector<GpuBuf<float>> d_anw(num_layers), d_fnw(num_layers);
    std::vector<char> has_anw(num_layers, 0), has_fnw(num_layers, 0);
    for (int l = 0; l < num_layers; ++l) {
        has_anw[l] = host_attn_norm[l].empty() ? 0 : 1;
        has_fnw[l] = host_ffn_norm[l].empty() ? 0 : 1;
        if (has_anw[l]) { d_anw[l].allocate(D); hipMemcpy(d_anw[l].data, host_attn_norm[l].data(), 4 * D, hipMemcpyHostToDevice); }
        if (has_fnw[l]) { d_fnw[l].allocate(D); hipMemcpy(d_fnw[l].data, host_ffn_norm[l].data(), 4 * D, hipMemcpyHostToDevice); }
    }

    // v1.5: pin host weight pages — per-layer H2D streams become stable DMA
    // (pageable bounce copies under display load were the v1.4 instability)
    // v1.5.1: pinning now happens inside HostFrozenGGUFMatrix::pinned_blocks
    // (hipHostMalloc staging, allocated lazily on first stream) — the previous
    // hipHostRegister-on-heap-vector scheme produced overlapping page
    // registrations (adjacent std::vector allocations share malloc pages) and
    // corrupted weight DMA under ROCm 10.1.

    GPUWeightStreamStaging gpu_staging;
    // v1.5.4 (Phase C): the legacy per-tensor staging allocate() is queue-
    // unused now — streaming reads the stage slab views via mat_for, resident
    // reads the slab views, and the PLE gather path is never exercised here
    // (the encode-loop stream call passes nullptr/0). Suite keeps allocate().

    // ---- v1.5.2 Phase A: resident-first weight slab --------------------------
    // One monolithic VRAM slab (256B-aligned per-tensor offsets) holding ALL
    // frozen layer weights: zero per-batch PCIe streaming when the model
    // fits. Q2(b): one pre-flight-checked monolithic hipMalloc attempt; on
    // failure clear HIP state and fall back cleanly to streaming — never an
    // OOM-retry loop (the ROCr VMM churn path behind the zeroed-buffer bug).
    DeviceBuffer<char> weight_slab;
    if (is_resident) {
        size_t total = B_weights;
        void* slab_p = nullptr;
        if (hipMalloc(&slab_p, total) != hipSuccess) {
            (void)hipGetLastError();  // clear error state before the fallback path
            std::cout << "[queue] weight slab alloc (" << (total >> 20)
                      << " MiB) failed -> STREAMING fallback\n";
            is_resident = false;
        } else {
            weight_slab.set_view(slab_p, total);
            weight_slab.owned = true;  // hipFree on normal return (teardown rule)
            gpu_staging.resident_weights = true;
            gpu_staging.res_layers.resize(size_t(num_layers) * 7);
            for (int l = 0; l < num_layers; ++l) {
                const HostGGUFLayerWeights& hw = host_layers[l];
                size_t off = size_t(l) * layer_bytes;
                DeviceFrozenGGUFMatrix& mq = gpu_staging.res_layers[size_t(l) * 7 + 0];
                DeviceFrozenGGUFMatrix& mk = gpu_staging.res_layers[size_t(l) * 7 + 1];
                DeviceFrozenGGUFMatrix& mv = gpu_staging.res_layers[size_t(l) * 7 + 2];
                DeviceFrozenGGUFMatrix& mo = gpu_staging.res_layers[size_t(l) * 7 + 3];
                DeviceFrozenGGUFMatrix& mg = gpu_staging.res_layers[size_t(l) * 7 + 4];
                DeviceFrozenGGUFMatrix& mu = gpu_staging.res_layers[size_t(l) * 7 + 5];
                DeviceFrozenGGUFMatrix& md = gpu_staging.res_layers[size_t(l) * 7 + 6];
                mq.bind_view(static_cast<char*>(slab_p) + off, bQ, model_desc.w_q_dtype); off += lq;
                mk.bind_view(static_cast<char*>(slab_p) + off, bK, model_desc.w_k_dtype); off += lk;
                mv.bind_view(static_cast<char*>(slab_p) + off, bV, model_desc.w_v_dtype); off += lv;
                mo.bind_view(static_cast<char*>(slab_p) + off, bO, model_desc.w_o_dtype); off += lo;
                mg.bind_view(static_cast<char*>(slab_p) + off, bG, model_desc.w_gate_dtype); off += lg;
                mu.bind_view(static_cast<char*>(slab_p) + off, bU, model_desc.w_up_dtype); off += lu;
                md.bind_view(static_cast<char*>(slab_p) + off, bDown, model_desc.w_down_dtype);
                mq.copy_from_host(hw.w_q);
                mk.copy_from_host(hw.w_k);
                mv.copy_from_host(hw.w_v);
                mo.copy_from_host(hw.w_o);
                mg.copy_from_host(hw.w_gate);
                mu.copy_from_host(hw.w_up);
                md.copy_from_host(hw.w_down);
            }
            hipDeviceSynchronize();
            std::cout << "[queue] resident slab: " << (total >> 20) << " MiB loaded ("
                      << (size_t(num_layers) * 7) << " tensors, stride " << (layer_bytes >> 20)
                      << " MiB/layer)\n";
        }
    }

    // ---- v1.5.4 Phase C: streaming machinery ---------------------------------
    // (Q5b) one persistent stage slab, two slots; (Q5c) packed host layout
    // mirroring the SAME a256 offsets, so one layer = ONE hipMemcpyAsync.
    if (!is_resident) {
        void* stage_p = nullptr;
        // Q2b: the BT pre-flight already reserved 2*layer_bytes in
        // B_vram_weights, so a failure here is a hard invariant — no retry
        // loop (ROCr VMM churn path).
        if (hipMalloc(&stage_p, 2 * layer_bytes) != hipSuccess) {
            (void)hipGetLastError();
            std::cerr << "[queue] stage slab alloc (" << (2 * layer_bytes >> 20)
                      << " MiB) failed — VRAM budget was pre-checked, aborting\n";
            exit(3);
        }
        const size_t tnb[7] = {bQ, bK, bV, bO, bG, bU, bDown};
        const FrozenWeightDtype dts[7] = {model_desc.w_q_dtype, model_desc.w_k_dtype,
                                          model_desc.w_v_dtype, model_desc.w_o_dtype,
                                          model_desc.w_gate_dtype, model_desc.w_up_dtype,
                                          model_desc.w_down_dtype};
        gpu_staging.bind_stream_slab(stage_p, num_layers, layer_bytes, tnb, dts);
        gpu_staging.stage_slab.owned = true;  // hipFree on normal return (teardown rule)
        for (int l = 0; l < num_layers; ++l)
            for (int k = 0; k < 7; ++k)
                TRAINER_RT_ASSERT(gpu_staging.stream_layers[size_t(l) * 7 + size_t(k)].ptr() != nullptr,
                                  "stream slot view null at l=%d k=%d", l, k);
        std::cout << "[queue] stage slab: " << (2 * layer_bytes >> 20) << " MiB (2 slots x "
                  << (layer_bytes >> 20) << " MiB/layer)\n";

        // (Q10 rule 5) RLIMIT_MEMLOCK pre-check before the big pinned slab.
        bool memlock_ok = true;
        {
            struct rlimit rl{};
            if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY)
                memlock_ok = B_weights <= (rl.rlim_cur / 10) * 9;
        }
        void* pack_p = nullptr;
        if (memlock_ok && hipHostMalloc(&pack_p, B_weights, hipHostMallocDefault) == hipSuccess) {
            gpu_staging.h_packed = static_cast<char*>(pack_p);
            gpu_staging.h_packed_pinned = true;
            std::cout << "[queue] streaming host: pinned packed slab " << (B_weights >> 20) << " MiB\n";
        } else {
            (void)hipGetLastError();
            // Q5c fallback: pageable slab + 2-slot pinned bounce ring filled
            // by CPU memcpy (the async DMA source must be pinned).
            size_t pad = (B_weights + size_t(4095)) & ~size_t(4095);
            pack_p = std::aligned_alloc(4096, pad);
            if (pack_p == nullptr) { std::cerr << "[queue] pageable host slab alloc failed\n"; exit(3); }
            gpu_staging.h_packed = static_cast<char*>(pack_p);
            gpu_staging.h_packed_pinned = false;
            void* ring_p = nullptr;
            if (hipHostMalloc(&ring_p, 2 * layer_bytes, hipHostMallocDefault) != hipSuccess) {
                (void)hipGetLastError();
                std::cerr << "[queue] pinned bounce ring alloc failed\n";
                exit(3);
            }
            gpu_staging.h_bounce = static_cast<char*>(ring_p);
            std::cout << "[queue] streaming host: PAGEABLE slab + " << (2 * layer_bytes >> 20)
                      << " MiB pinned bounce ring\n";
        }
        for (int l = 0; l < num_layers; ++l) {
            char* dst = gpu_staging.h_packed + size_t(l) * layer_bytes;
            const HostFrozenGGUFMatrix* hs[7] = {&host_layers[l].w_q, &host_layers[l].w_k,
                                                  &host_layers[l].w_v, &host_layers[l].w_o,
                                                  &host_layers[l].w_gate, &host_layers[l].w_up,
                                                  &host_layers[l].w_down};
            size_t off = 0;
            for (int k = 0; k < 7; ++k) {
                size_t bytes = (hs[k]->dtype == FROZEN_Q8_0)
                             ? hs[k]->q8.size() * sizeof(block_q8_0)
                             : hs[k]->q4.size() * sizeof(block_q4_0);
                const void* src = (hs[k]->dtype == FROZEN_Q8_0)
                                ? static_cast<const void*>(hs[k]->q8.data())
                                : static_cast<const void*>(hs[k]->q4.data());
                std::memcpy(dst + off, src, bytes);
                off += (bytes + size_t(255)) & ~size_t(255);
            }
            TRAINER_RT_ASSERT(off == layer_bytes, "packed layer %d stride %zu != %zu",
                              l, off, layer_bytes);
        }
        std::cout << "[queue] packed " << num_layers << " layers (" << (B_weights >> 20)
                  << " MiB) for single-copy streaming\n";
    }
    Arena enc_arena(size_t(BT) * ENC_TOK + (1u << 20));
    GpuBuf<float> xa(enc_arena.slice<float>(BT * D), BT * D), xb(enc_arena.slice<float>(BT * D), BT * D), xn(enc_arena.slice<float>(BT * D), BT * D);
    GpuBuf<float> ql(enc_arena.slice<float>(BT * D), BT * D), kl(enc_arena.slice<float>(BT * D_kv), BT * D_kv), vl(enc_arena.slice<float>(BT * D_kv), BT * D_kv);
    GpuBuf<float> qr(enc_arena.slice<float>(BT * D), BT * D), kr(enc_arena.slice<float>(BT * D_kv), BT * D_kv), ao(enc_arena.slice<float>(BT * D), BT * D);
    GpuBuf<float> etmp(enc_arena.slice<float>(BT * D), BT * D);
    GpuBuf<float> fa(enc_arena.slice<float>(BT * M_ffn), BT * M_ffn), fb(enc_arena.slice<float>(BT * M_ffn), BT * M_ffn), fg(enc_arena.slice<float>(BT * M_ffn), BT * M_ffn);
    GpuBuf<float> emn(enc_arena.slice<float>(BT), BT), ers(enc_arena.slice<float>(BT), BT);
    GpuBuf<block_q8_1> q8D(enc_arena.slice<block_q8_1>(BT * nb_D), BT * nb_D), q8M(enc_arena.slice<block_q8_1>(BT * nb_M), BT * nb_M);
    GpuBuf<int> d_cu(enc_arena.slice<int>(BT + 2), BT + 2), d_ids(enc_arena.slice<int>(BT), BT);

    // encoder forward for a batch -> device ptr with final-normed hidden states
    auto encode = [&](const std::vector<int>& ids, const std::vector<int>& cu) {
        int T = int(ids.size()), B = int(cu.size()) - 1, S_len = 0;
        for (int i = 0; i < B; ++i) S_len = std::max(S_len, cu[i + 1] - cu[i]);
        // v1.5.4 (Q10 rule 2): retire the previous batch's pinned-buffer DMAs
        // before the host reuses meta_stage/emb_stage (no per-micro-batch
        // device sync under --grad-accum K > 1 — the event is the fence).
        // Sync-default: uploads are blocking hipMemcpy, reuse is safe without
        // the fence; events only exist in the async opt-in path.
        if (q_async) hipEventSynchronize(ev_upload);
        std::memcpy(meta_stage, ids.data(), size_t(T) * sizeof(int));
        QMEMCPY(d_ids.data, meta_stage, size_t(T) * sizeof(int), hipMemcpyHostToDevice);
        std::memcpy(meta_stage, cu.data(), size_t(B + 1) * sizeof(int));
        QMEMCPY(d_cu.data, meta_stage, size_t(B + 1) * sizeof(int), hipMemcpyHostToDevice);
        for (int t = 0; t < T; ++t)
            std::memcpy(emb_stage + size_t(t) * D, emb_host.data() + size_t(ids[t]) * D, size_t(D) * 4);
        QMEMCPY(xa.data, emb_stage, size_t(T) * D * 4, hipMemcpyHostToDevice);
        if (q_async) hipEventRecord(ev_upload, compute_stream);
        QLAUNCH(kernel_layernorm_fwd, dim3(T), dim3(64),xa.data, d_emb_norm.data, nullptr, xb.data, emn.data, ers.data, T, D, 1e-5f);
        float* xin = xb.data;
        float* xout = xa.data;
        // v1.5.4 (Q5): prefetch prologue — layer 0 into slot 0. Async opt-in:
        // fenced with ev_comp_done[0] because under --grad-accum K > 1 the
        // previous micro-batch may still be reading slot 0 (no device sync
        // between micro-batches). Sync-default: single-stream program order
        // makes the fences redundant; transfers stay stream-ordered.
        if (!is_resident) {
            if (q_async) hipStreamWaitEvent(copy_stream, ev_comp_done[0], 0);
            char* dst0 = gpu_staging.stage_slab.data;
            const char* src0;
            if (gpu_staging.h_packed_pinned) {
                src0 = gpu_staging.h_packed;
            } else {
                if (q_async) hipEventSynchronize(ev_h2d_done[0]);  // ring slot 0 free
                std::memcpy(gpu_staging.h_bounce, gpu_staging.h_packed, gpu_staging.layer_stride);
                src0 = gpu_staging.h_bounce;
            }
            if (q_async)
                hipMemcpyAsync(dst0, src0, gpu_staging.layer_stride, hipMemcpyHostToDevice, copy_stream);
            else
                hipMemcpy(dst0, src0, gpu_staging.layer_stride, hipMemcpyHostToDevice);
            if (q_async) hipEventRecord(ev_h2d_done[0], copy_stream);
            gpu_staging.total_streamed_bytes += gpu_staging.layer_stride;
        }
        for (int l = 0; l < num_layers; ++l) {
            const int cur = l & 1, nxt = (l + 1) & 1;
            if (!is_resident) {
                // Q5 prefetch (async opt-in): enqueue layer l+1 into slot nxt
                // once prior compute on that slot retired (ev_comp_done
                // fence), then hold compute until slot cur's H2D retired.
                // Sync-default: one stream = program order serializes
                // copy(l+1) behind compute(l-1, same slot) — no fences.
                if (l + 1 < num_layers) {
                    if (q_async) hipStreamWaitEvent(copy_stream, ev_comp_done[nxt], 0);
                    char* dst1 = gpu_staging.stage_slab.data + size_t(nxt) * gpu_staging.layer_stride;
                    const char* src1;
                    if (gpu_staging.h_packed_pinned) {
                        src1 = gpu_staging.h_packed + size_t(l + 1) * gpu_staging.layer_stride;
                    } else {
                        if (q_async) hipEventSynchronize(ev_h2d_done[nxt]);  // ring slot nxt free
                        std::memcpy(gpu_staging.h_bounce + size_t(nxt) * gpu_staging.layer_stride,
                                    gpu_staging.h_packed + size_t(l + 1) * gpu_staging.layer_stride,
                                    gpu_staging.layer_stride);
                        src1 = gpu_staging.h_bounce + size_t(nxt) * gpu_staging.layer_stride;
                    }
                    if (q_async)
                        hipMemcpyAsync(dst1, src1, gpu_staging.layer_stride, hipMemcpyHostToDevice, copy_stream);
                    else
                        hipMemcpy(dst1, src1, gpu_staging.layer_stride, hipMemcpyHostToDevice);
                    if (q_async) hipEventRecord(ev_h2d_done[nxt], copy_stream);
                    gpu_staging.total_streamed_bytes += gpu_staging.layer_stride;
                }
                if (q_async) hipStreamWaitEvent(compute_stream, ev_h2d_done[cur], 0);
            }
            bool loc = (layer_sched[l] == LAYER_ATTN_LOCAL);
            float theta = loc ? model_desc.local_rope_theta : model_desc.rope_theta;
            int win = loc ? model_desc.attention_window_size : 0;
            if (has_anw[l]) QLAUNCH(kernel_layernorm_fwd, dim3(T), dim3(64),xin, d_anw[l].data, nullptr, xn.data, emn.data, ers.data, T, D, 1e-5f);
            else QLAUNCH(kernel_vector_copy, dim3(div_ceil(T * D, 64)), dim3(64), xn.data, xin, T * D);
            QLAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T * nb_D, 64)), dim3(64), xn.data, q8D.data, T * nb_D);
            QLAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D, 32), T), dim3(32, 1),
                       gpu_staging.mat_for(l, 0).ptr(), q8D.data, ql.data, T, D, nb_D, gpu_staging.mat_for(l, 0).is_q4_0());
            QLAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D_kv, 32), T), dim3(32, 1),
                       gpu_staging.mat_for(l, 1).ptr(), q8D.data, kl.data, T, D_kv, nb_D, gpu_staging.mat_for(l, 1).is_q4_0());
            QLAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D_kv, 32), T), dim3(32, 1),
                       gpu_staging.mat_for(l, 2).ptr(), q8D.data, vl.data, T, D_kv, nb_D, gpu_staging.mat_for(l, 2).is_q4_0());
            int qp = T * H_q * (Dh / 2), kp = T * H_kv * (Dh / 2);
            QLAUNCH(kernel_rope_forward, dim3(div_ceil(qp, 64)), dim3(64), ql.data, qr.data, d_cu.data, T, B, S_len, H_q, Dh, theta);
            QLAUNCH(kernel_rope_forward, dim3(div_ceil(kp, 64)), dim3(64), kl.data, kr.data, d_cu.data, T, B, S_len, H_kv, Dh, theta);
            QLAUNCH(kernel_flash_attention_windowed_forward, dim3(div_ceil(T * H_q, 64)), dim3(64),
                       qr.data, kr.data, vl.data, d_cu.data, etmp.data, ao.data, T, B, S_len, H_q, H_kv, Dh, false, win);
            if (getenv("V14DBG")) { hipDeviceSynchronize(); fprintf(stderr, "[dbg] layer %d attn ok\n", l); }
            QLAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T * nb_D, 64)), dim3(64), ao.data, q8D.data, T * nb_D);
            QLAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D, 32), T), dim3(32, 1),
                       gpu_staging.mat_for(l, 3).ptr(), q8D.data, etmp.data, T, D, nb_D, gpu_staging.mat_for(l, 3).is_q4_0());
            QLAUNCH(kernel_vector_add, dim3(div_ceil(T * D, 64)), dim3(64), xout, xin, etmp.data, T * D);
            if (has_fnw[l]) QLAUNCH(kernel_layernorm_fwd, dim3(T), dim3(64),xout, d_fnw[l].data, nullptr, xn.data, emn.data, ers.data, T, D, 1e-5f);
            else QLAUNCH(kernel_vector_copy, dim3(div_ceil(T * D, 64)), dim3(64), xn.data, xout, T * D);
            QLAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T * nb_D, 64)), dim3(64), xn.data, q8D.data, T * nb_D);
            QLAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(M_ffn, 32), T), dim3(32, 1),
                       gpu_staging.mat_for(l, 4).ptr(), q8D.data, fa.data, T, M_ffn, nb_D, gpu_staging.mat_for(l, 4).is_q4_0());
            QLAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(M_ffn, 32), T), dim3(32, 1),
                       gpu_staging.mat_for(l, 5).ptr(), q8D.data, fb.data, T, M_ffn, nb_D, gpu_staging.mat_for(l, 5).is_q4_0());
            QLAUNCH(kernel_geglu_forward, dim3(div_ceil(T * M_ffn, 64)), dim3(64), fa.data, fb.data, fg.data, T * M_ffn);
            QLAUNCH(kernel_quantize_fp32_to_q8_1, dim3(div_ceil(T * nb_M, 64)), dim3(64), fg.data, q8M.data, T * nb_M);
            QLAUNCH(kernel_gguf_forward_dp4a, dim3(div_ceil(D, 32), T), dim3(32, 1),
                       gpu_staging.mat_for(l, 6).ptr(), q8M.data, etmp.data, T, D, nb_M, gpu_staging.mat_for(l, 6).is_q4_0());
            QLAUNCH(kernel_vector_add, dim3(div_ceil(T * D, 64)), dim3(64), xout, xout, etmp.data, T * D);
            if (!is_resident && q_async) hipEventRecord(ev_comp_done[cur], compute_stream);
            std::swap(xin, xout);
        }
        QLAUNCH(kernel_layernorm_fwd, dim3(T), dim3(64),xin, d_final_norm.data, nullptr, xn.data, emn.data, ers.data, T, D, 1e-5f);
        // v1.5.4: no host sync here — the head launches below are on the same
        // compute_stream (program order), and the per-step device sync (Q10)
        // retires everything once per training step.
        return xn.data;
    };

    // ---- head: exact DecisionModel port -----------------------------------------
    QueueHead head;
    for (int l = 0; l < 2; ++l) {
        std::string p = "head.layers." + std::to_string(l) + ".";
        head.add(p + "norm1.weight", D, 1); head.add(p + "norm1.bias", D, 1);
        head.add(p + "self_attn.in_proj.weight", 3 * D, D); head.add(p + "self_attn.in_proj.bias", 3 * D, 1);
        head.add(p + "self_attn.out_proj.weight", D, D);    head.add(p + "self_attn.out_proj.bias", D, 1);
        head.add(p + "norm2.weight", D, 1); head.add(p + "norm2.bias", D, 1);
        head.add(p + "linear1.weight", 4 * D, D); head.add(p + "linear1.bias", 4 * D, 1);
        head.add(p + "linear2.weight", D, 4 * D); head.add(p + "linear2.bias", D, 1);
    }
    head.add("type_emb.weight", 3, D);
    head.add("scorer.0.weight", D, 1); head.add("scorer.0.bias", D, 1);
    head.add("scorer.1.weight", D, D); head.add("scorer.1.bias", D, 1);
    head.add("scorer.3.weight", 1, D); head.add("scorer.3.bias", 1, 1);
    torch_init_head(head, 42);

    // activation scratch
    Arena head_arena(size_t(BT) * HEAD_TOK + (1u << 20));
    GpuBuf<float> r0(head_arena.slice<float>(BT * D), BT * D), h1(head_arena.slice<float>(BT * D), BT * D);  // h2 lives in W0 (diet Stage 1)
    GpuBuf<float> xn1(head_arena.slice<float>(BT * D), BT * D), xn2(head_arena.slice<float>(BT * D), BT * D);
    GpuBuf<float> qkv(head_arena.slice<float>(BT * 3 * D), BT * 3 * D), attn(head_arena.slice<float>(BT * D), BT * D);  // attnp dropped: fused residual
    GpuBuf<float> f1(head_arena.slice<float>(BT * 4 * D), BT * 4 * D), g1(head_arena.slice<float>(BT * 4 * D), BT * 4 * D);  // f2 dropped: fused residual
    GpuBuf<float> m1a(head_arena.slice<float>(BT), BT), r1a(head_arena.slice<float>(BT), BT), m2a(head_arena.slice<float>(BT), BT), r2a(head_arena.slice<float>(BT), BT);
    GpuBuf<float> m1b(head_arena.slice<float>(BT), BT), r1b(head_arena.slice<float>(BT), BT), m2b(head_arena.slice<float>(BT), BT), r2b(head_arena.slice<float>(BT), BT);
    // Head-arena diet, stage 1: one arena slice per strictly
    // ordered lifetime group; every downstream name is a non-owning view, so
    // the fwd/bwd lambdas keep their original buffer names. h2 is W0's forward
    // tenant, mhid gG's, s1v W1's, s2v/dsc W2's; dqkv views f1's first 3 units
    // (f1 is dead from each layer's gelu_bwd until the next layer's fwd
    // recompute). sn keeps its own slice ({mhid, sn, dsc} coexist in the
    // scorer window — the window minimum). All orderings are guaranteed by
    // single-stream program order.
    GpuBuf<float> W0(head_arena.slice<float>(BT * D), BT * D);  // fwd h2 | bwd dxn2 -> dattn -> dxn1
    GpuBuf<float> W1(head_arena.slice<float>(BT * D), BT * D);  // scorer s1v | bwd tmpA
    GpuBuf<float> W2(head_arena.slice<float>(BT * D), BT * D);  // scorer s2v -> dsc | bwd tmpB
    GpuBuf<float> gG(head_arena.slice<float>(BT * D), BT * D);  // scorer mhid | bwd grad-carrier G
    GpuBuf<float> sn(head_arena.slice<float>(BT * D), BT * D);
    GpuBuf<float> h2(W0.data, BT * D), mhid(gG.data, BT * D);
    GpuBuf<float> s1v(W1.data, BT * D), s2v(W2.data, BT * D), dsc(W2.data, BT * D);
    GpuBuf<float> G(gG.data, BT * D), tmpA(W1.data, BT * D), tmpB(W2.data, BT * D);
    GpuBuf<float> dxn2(W0.data, BT * D), dattn(W0.data, BT * D), dxn1(W0.data, BT * D);
    GpuBuf<float> dqkv(f1.data, BT * 3 * D);  // non-owning view into f1[0:3]
    GpuBuf<float> gsc(head_arena.slice<float>(BT), BT), mm(head_arena.slice<float>(BT), BT), rr(head_arena.slice<float>(BT), BT);
    GpuBuf<float> s3v(gsc.data, BT);  // logits read back (sync D2H) before gsc grad upload
    GpuBuf<float> Drow(head_arena.slice<float>(BT * H_q), BT * H_q), Mrow(head_arena.slice<float>(BT * H_q), BT * H_q), Srow(head_arena.slice<float>(BT * H_q), BT * H_q);
    GpuBuf<float> n2in_a(head_arena.slice<float>(BT * D), BT * D), n2in_b(head_arena.slice<float>(BT * D), BT * D); // norm2 inputs (saved before residual clobber)
    GpuBuf<int> d_mpos(head_arena.slice<int>(BT), BT), d_tqt(head_arena.slice<int>(BT), BT);
    enc_arena.check("encoder");
    head_arena.check("head");

    struct BatchSpan { int s0, s1, t0, t1; };
    auto make_batches = [&](const TokenIdBridgeBatchV2& ds) {
        // v1.5.1: validate the whole dataset up front — before any H2D upload
        // or kernel launch. Oversize/negative lengths, marker-count overflow
        // and out-of-range marker positions abort here instead of corrupting
        // the BT-sized device buffers mid-run.
        int mi = 0;
        for (int s = 0; s < int(ds.num_sequences); ++s) {
            int L = ds.cu_seqlens[s + 1] - ds.cu_seqlens[s];
            int nm = ds.n_markers[s];
            if (L < 0 || nm < 0) {
                std::cerr << "[queue] invalid negative length/markers at sequence " << s << "\n";
                exit(2);
            }
            if (L > 3840) {
                std::cerr << "[queue] sequence " << s << " length " << L
                          << " exceeds max supported 3840 tokens (shared softmax buffer sc[3840])\n";
                exit(2);
            }
            if (L > BT) {
                std::cerr << "[queue] sequence " << s << " length " << L
                          << " exceeds --batch-tokens " << BT
                          << "; increase --batch-tokens (up to 3840) or truncate sequences\n";
                exit(2);
            }
            if (nm > BT) {
                std::cerr << "[queue] sequence " << s << " marker count " << nm
                          << " exceeds --batch-tokens " << BT << "\n";
                exit(2);
            }
            for (int k = 0; k < nm; ++k) {
                int mp = ds.marker_pos[mi + k];
                if (mp < 0 || mp >= L) {
                    std::cerr << "[queue] sequence " << s << " marker_pos " << mp
                              << " out of range [0, " << L << ")\n";
                    exit(2);
                }
            }
            mi += nm;
        }
        std::vector<BatchSpan> out;
        int b = 0;
        while (b < int(ds.num_sequences)) {
            int e = b, tok = 0, m_tok = 0;
            while (e < int(ds.num_sequences) &&
                   (e - b) < (BT + 1) &&
                   tok + (ds.cu_seqlens[e + 1] - ds.cu_seqlens[e]) <= BT &&
                   m_tok + ds.n_markers[e] <= BT) {
                tok += ds.cu_seqlens[e + 1] - ds.cu_seqlens[e];
                m_tok += ds.n_markers[e];
                ++e;
            }
            if (e == b) e = b + 1;
            out.push_back({b, e, ds.cu_seqlens[b], ds.cu_seqlens[e]});
            b = e;
        }
        return out;
    };

    TokenIdBridgeBatchV2 train, val;
    if (!load_token_id_bridge_file_v2(cli.rtok_path.c_str(), train)) { std::cerr << "[queue] rtok load failed\n"; return 2; }
    bool has_val = !cli.val_rtok_path.empty();
    if (has_val && !load_token_id_bridge_file_v2(cli.val_rtok_path.c_str(), val)) { std::cerr << "[queue] val rtok load failed\n"; return 2; }
    auto batches = make_batches(train);
    std::cout << "[queue] train " << train.num_sequences << " seqs " << train.total_tokens << " toks -> "
              << batches.size() << " batches; val " << (has_val ? int(val.num_sequences) : 0) << " seqs\n";

    auto build_meta = [&](const TokenIdBridgeBatchV2& ds, const BatchSpan& sp,
                          std::vector<int>& cu, std::vector<int>& tqt, std::vector<int>& gp_,
                          std::vector<int>& gv, std::vector<int>& qt, std::vector<int>& ocu) {
        cu = {0}; tqt.clear(); gp_.clear(); gv.clear(); qt.clear(); ocu = {0};
        int mi = 0;
        for (int s = 0; s < sp.s0; ++s) mi += ds.n_markers[s];
        for (int s = sp.s0; s < sp.s1; ++s) {
            int L = ds.cu_seqlens[s + 1] - ds.cu_seqlens[s];
            int b0 = cu.back();
            cu.push_back(b0 + L);
            tqt.insert(tqt.end(), L, ds.qtype[s]);
            for (int k = 0; k < ds.n_markers[s]; ++k) gp_.push_back(b0 + ds.marker_pos[mi + k]);
            mi += ds.n_markers[s];
            gv.push_back(ds.gold[s]);
            qt.push_back(ds.qtype[s]);
            ocu.push_back(ocu.back() + ds.n_markers[s]);
        }
    };

    int global_step = 0;
    // v1.5.3 (Q4): apply_update=false runs fwd+bwd only — grads accumulate
    // unnormalized into p.g (dw kernels are +=) and the caller owns the
    // zero-before-group / single-scaled-AdamW-after-group cadence for
    // --grad-accum K > 1. grad_denom > 0 makes the option CE produce
    // unnormalized per-question grads (default 0 keeps the 1/B mean).
    auto run_batch = [&](const TokenIdBridgeBatchV2& ds, const BatchSpan& sp, bool with_grad,
                         std::vector<float>* scores_out,
                         bool apply_update = true, float grad_denom = 0.0f,
                         long long* nq_out = nullptr) {
        int T = sp.t1 - sp.t0, B = sp.s1 - sp.s0;
        std::vector<int> cu, tqt, gp_, gv, qt, ocu;
        build_meta(ds, sp, cu, tqt, gp_, gv, qt, ocu);
        int M = int(gp_.size()), Bq = int(gv.size());
        std::vector<int> ids(ds.input_token_ids.begin() + sp.t0, ds.input_token_ids.begin() + sp.t1);
        // v1.5.2 (Q12): host-side envelope scan — catches every data-dependent
        // OOB gather/scatter index before a single GPU packet enters the ring.
        TRAINER_RT_ASSERT(T > 0 && T <= BT, "batch T=%d exceeds BT=%d", T, BT);
        TRAINER_RT_ASSERT(B > 0 && B + 1 <= BT + 2, "batch B=%d exceeds BT=%d", B, BT);
        TRAINER_RT_ASSERT(M >= 0 && M <= BT, "markers M=%d exceed BT=%d", M, BT);
        TRAINER_RT_ASSERT(!cu.empty() && cu.front() == 0 && cu.back() == T,
                          "cu_seqlens inconsistent with T=%d", T);
        for (int b2 = 0; b2 < B; ++b2) {
            int Ls = cu[b2 + 1] - cu[b2];
            TRAINER_RT_ASSERT(Ls > 0 && Ls <= 3840, "seq %d len=%d exceeds the 3840-token cap", b2, Ls);
            // v1.5.3 (Q12): a zero-marker sequence would become a 0-option CE
            // "question" below and read/write opt_scores/probs out of bounds
            // (pre-existing host OOB, first surfaced by the grad-accum tests).
            // The option-CE contract requires >= 1 marker per sequence — fail
            // fast here instead of corrupting host memory.
            TRAINER_RT_ASSERT(ds.n_markers[sp.s0 + b2] >= 1,
                              "seq %d has zero option markers (CE contract)", sp.s0 + b2);
        }
        for (int t2 = 0; t2 < T; ++t2)
            TRAINER_RT_ASSERT((unsigned)ids[t2] < (unsigned)model_desc.vocab_size,
                              "token id %d out of vocab at t=%d", ids[t2], t2);
        for (int m2 = 0; m2 < M; ++m2)
            TRAINER_RT_ASSERT(gp_[m2] >= 0 && gp_[m2] < T,
                              "marker pos %d out of range at m=%d (T=%d)", gp_[m2], m2, T);
        // v1.5.4 (Q10 rule 2): retire the previous batch's pinned-buffer DMAs
        // before reusing meta_stage; record ev_upload AFTER these copies so
        // encode()'s fence at the top of the same batch covers them too.
        // Sync-default: QMEMCPY is a blocking hipMemcpy — no fence needed.
        if (q_async) hipEventSynchronize(ev_upload);
        if (T > 0) {
            std::memcpy(meta_stage, tqt.data(), size_t(T) * sizeof(int));
            QMEMCPY(d_tqt.data, meta_stage, size_t(T) * sizeof(int), hipMemcpyHostToDevice);
        }
        if (M > 0) {
            std::memcpy(meta_stage, gp_.data(), size_t(M) * sizeof(int));
            QMEMCPY(d_mpos.data, meta_stage, size_t(M) * sizeof(int), hipMemcpyHostToDevice);
        }
        if (q_async) hipEventRecord(ev_upload, compute_stream);
        // v1.5: Pcache removed — probs recomputed in the backward kernels
        if (getenv("V14DBG")) fprintf(stderr, "[dbg] batch T=%d B=%d M=%d: encoding...\n", T, B, M);
        float* enc = encode(ids, cu);
        if (getenv("V14DBG")) fprintf(stderr, "[dbg] encode done\n");

        // forward: r0 = enc + type_emb
        QLAUNCH(kernel_vector_copy, dim3(div_ceil(T * D, 64)), dim3(64),r0.data, enc, T * D);
        QLAUNCH(kernel_add_qtype_emb, dim3(div_ceil(T * D, 64)), dim3(64),r0.data, head.get("type_emb.weight")->w.data, d_tqt.data, T, D);
        float* res = r0.data;
        float *h_a = h1.data, *h_b = h2.data;
        float *L1m = m1a.data, *L1r = r1a.data, *L2m = m2a.data, *L2r = r2a.data;
        float *L1mb = m1b.data, *L1rb = r1b.data, *L2mb = m2b.data, *L2rb = r2b.data;
        for (int l = 0; l < 2; ++l) {
            std::string p = "head.layers." + std::to_string(l) + ".";
            float* out_r = (l == 0) ? h_a : h_b;
            float* ln1m = (l == 0) ? L1m : L1mb, *ln1r = (l == 0) ? L1r : L1rb;
            float* ln2m = (l == 0) ? L2m : L2mb, *ln2r = (l == 0) ? L2r : L2rb;
            QLAUNCH(kernel_layernorm_fwd, dim3(T), dim3(64),res, head.get(p + "norm1.weight")->w.data, head.get(p + "norm1.bias")->w.data,
                                            xn1.data, ln1m, ln1r, T, D, 1e-5f);
            QLAUNCH(kernel_dense_gemm_forward_fdot2, dim3(div_ceil(3 * D, 32), T), dim3(32, 1),
                       xn1.data, head.get(p + "self_attn.in_proj.weight")->w.data,
                       head.get(p + "self_attn.in_proj.bias")->w.data, qkv.data, T, D, 3 * D);
            for (int b = 0; b < B; ++b) {
                int L = cu[b + 1] - cu[b];
                if (L <= 1) continue;
                QLAUNCH(kernel_head_mha_fwd, dim3(dim3(L, H_q)), dim3(64),qkv.data + int64_t(cu[b]) * 3 * D,
                                                          attn.data + int64_t(cu[b]) * D,
                                                          Mrow.data + int64_t(cu[b]) * H_q,
                                                          Srow.data + int64_t(cu[b]) * H_q,
                                                          L, H_q, Dh);
            }
            // v1.5.3 diet Stage 1: out_proj residual fused into the GEMM
            // epilogue (attnp slice eliminated, numerics unchanged)
            QLAUNCH(kernel_dense_gemm_forward_fdot2_residual, dim3(div_ceil(D, 32), T), dim3(32, 1),
                       attn.data, head.get(p + "self_attn.out_proj.weight")->w.data,
                       head.get(p + "self_attn.out_proj.bias")->w.data, res, out_r, T, D, D);
            QLAUNCH(kernel_vector_copy, dim3(div_ceil(T * D, 64)), dim3(64),(l == 0) ? n2in_a.data : n2in_b.data, out_r, T * D);
            QLAUNCH(kernel_layernorm_fwd, dim3(T), dim3(64),out_r, head.get(p + "norm2.weight")->w.data, head.get(p + "norm2.bias")->w.data,
                                            xn2.data, ln2m, ln2r, T, D, 1e-5f);
            QLAUNCH(kernel_dense_gemm_forward_fdot2, dim3(div_ceil(4 * D, 32), T), dim3(32, 1),
                       xn2.data, head.get(p + "linear1.weight")->w.data, head.get(p + "linear1.bias")->w.data, f1.data, T, D, 4 * D);
            QLAUNCH(kernel_gelu_fwd, dim3(div_ceil(T * 4 * D, 64)), dim3(64), f1.data, g1.data, T * 4 * D);
            // v1.5.3 diet Stage 1: linear2 residual fused into the GEMM
            // epilogue (f2 slice eliminated, numerics unchanged; c_prev
            // aliases y — per-element read-before-write, no hazard)
            QLAUNCH(kernel_dense_gemm_forward_fdot2_residual, dim3(div_ceil(D, 32), T), dim3(32, 1),
                       g1.data, head.get(p + "linear2.weight")->w.data,
                       head.get(p + "linear2.bias")->w.data, out_r, out_r, T, 4 * D, D);
            res = out_r;
        }
        QLAUNCH(kernel_gather_rows, dim3(div_ceil(M * D, 64)), dim3(64),res, d_mpos.data, mhid.data, M, D);
        QLAUNCH(kernel_layernorm_fwd, dim3(M), dim3(64),mhid.data, head.get("scorer.0.weight")->w.data, head.get("scorer.0.bias")->w.data,
                                        sn.data, mm.data, rr.data, M, D, 1e-5f);
        QLAUNCH(kernel_dense_gemm_forward_fdot2, dim3(div_ceil(D, 32), M), dim3(32, 1),
                   sn.data, head.get("scorer.1.weight")->w.data, head.get("scorer.1.bias")->w.data, s1v.data, M, D, D);
        QLAUNCH(kernel_gelu_fwd, dim3(div_ceil(M * D, 64)), dim3(64), s1v.data, s2v.data, M * D);
        QLAUNCH(kernel_dense_gemm_forward_fdot2, dim3(1, M), dim3(32, 1),
                   s2v.data, head.get("scorer.3.weight")->w.data, head.get("scorer.3.bias")->w.data, s3v.data, M, D, 1);
        if (getenv("V14DBG")) fprintf(stderr, "[dbg] head fwd done\n");
        // v1.5 FIX (the "Page not present" fault): this option-CE is HOST code.
        // It must never receive GPU-only pointers. Scores come down, probs and
        // grads are computed on the host, the grad goes back up for backward.
        // v1.5.4: async on compute_stream + stream sync (a sync hipMemcpy on
        // the legacy stream would not order against compute_stream).
        std::vector<float> h_sc(M), h_pr(M), h_gr(M, 0.f);
        QMEMCPY(h_sc.data(), s3v.data, M * 4, hipMemcpyDeviceToHost);
        if (q_async) hipStreamSynchronize(compute_stream);  // sync-default QMEMCPY is already blocking
        LayaStepMetrics met = compute_laya_variable_k_option_ce_and_backward(
            h_sc.data(), ocu.data(), gv.data(), h_pr.data(),
            with_grad ? h_gr.data() : nullptr, Bq, nullptr, grad_denom);
        if (nq_out != nullptr) *nq_out += Bq;
        if (with_grad) QMEMCPY(gsc.data, h_gr.data(), M * 4, hipMemcpyHostToDevice);
        if (scores_out) scores_out->swap(h_sc);
        if (!with_grad) return met.loss;

        // ---- backward: head only ------------------------------------------------
        if (apply_update)
            for (auto& p : head.params) zero_device_buffer_in_stream(p.g, compute_stream);
        // scorer
        QLAUNCH(kernel_dense_gemm_backward_dw_db_fdot2, dim3(div_ceil(D, 64)), dim3(64),
                   s2v.data, gsc.data, head.get("scorer.3.weight")->g.data, head.get("scorer.3.bias")->g.data, M, D, 1);
        QLAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(D, 32), M), dim3(32, 1),
                   gsc.data, head.get("scorer.3.weight")->w.data, s2v.data, M, D, 1);
        QLAUNCH(kernel_gelu_bwd, dim3(div_ceil(M * D, 64)), dim3(64), s2v.data, s1v.data, s1v.data, M * D);
        QLAUNCH(kernel_dense_gemm_backward_dw_db_fdot2, dim3(div_ceil(D * D, 64)), dim3(64),
                   sn.data, s1v.data, head.get("scorer.1.weight")->g.data, head.get("scorer.1.bias")->g.data, M, D, D);
        QLAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(D, 32), M), dim3(32, 1),
                   s1v.data, head.get("scorer.1.weight")->w.data, sn.data, M, D, D);
        QLAUNCH(kernel_layernorm_bwd_dx, dim3(M, 1), dim3(64), sn.data, mhid.data, head.get("scorer.0.weight")->w.data,
                   mm.data, rr.data, dsc.data, M, D);
        QLAUNCH(kernel_layernorm_bwd_wb, dim3(div_ceil(D, 64)), dim3(64),
                   sn.data, mhid.data, mm.data, rr.data, head.get("scorer.0.weight")->g.data, head.get("scorer.0.bias")->g.data, M, D);
        hipMemsetAsync(G.data, 0, G.bytes(), compute_stream);  // v1.5.4 (Q10 rule 3)
        QLAUNCH(kernel_add_rows, dim3(div_ceil(M * D, 64)), dim3(64),G.data, dsc.data, d_mpos.data, M, D);
        // head layers in reverse; G = grad wrt layer output; result = grad wrt layer input
        for (int l = 1; l >= 0; --l) {
            std::string p = "head.layers." + std::to_string(l) + ".";
            float* res_in = (l == 0) ? r0.data : h1.data;
            float* attn_in = res_in;      // attention saw the same residual input
            float* m2 = (l == 0) ? m2a.data : m2b.data;
            float* r2 = (l == 0) ? r2a.data : r2b.data;
            float* lnm1 = (l == 0) ? m1a.data : m1b.data;
            float* lnrl = (l == 0) ? r1a.data : r1b.data;
            // Layer 0's forward activations (xn1/qkv/attn/xn2/f1/g1 are shared
            // buffers, overwritten by layer 1's forward) must be recomputed
            // from the intact layer-0 input and the saved n2in_a before the
            // backward consumes them.
            if (l == 0) {
                QLAUNCH(kernel_layernorm_fwd, dim3(T), dim3(64),res_in, head.get(p + "norm1.weight")->w.data,
                                                head.get(p + "norm1.bias")->w.data,
                                                xn1.data, lnm1, lnrl, T, D, 1e-5f);
                QLAUNCH(kernel_dense_gemm_forward_fdot2, dim3(div_ceil(3 * D, 32), T), dim3(32, 1),
                           xn1.data, head.get(p + "self_attn.in_proj.weight")->w.data,
                           head.get(p + "self_attn.in_proj.bias")->w.data, qkv.data, T, D, 3 * D);
                for (int b = 0; b < B; ++b) {
                    int L = cu[b + 1] - cu[b];
                    if (L <= 1) continue;
                    QLAUNCH(kernel_head_mha_fwd, dim3(dim3(L, H_q)), dim3(64),qkv.data + int64_t(cu[b]) * 3 * D,
                                                              attn.data + int64_t(cu[b]) * D,
                                                              Mrow.data + int64_t(cu[b]) * H_q,
                                                              Srow.data + int64_t(cu[b]) * H_q,
                                                              L, H_q, Dh);
                }
                QLAUNCH(kernel_layernorm_fwd, dim3(T), dim3(64),n2in_a.data, head.get(p + "norm2.weight")->w.data,
                                                head.get(p + "norm2.bias")->w.data,
                                                xn2.data, m2, r2, T, D, 1e-5f);
                QLAUNCH(kernel_dense_gemm_forward_fdot2, dim3(div_ceil(4 * D, 32), T), dim3(32, 1),
                           xn2.data, head.get(p + "linear1.weight")->w.data,
                           head.get(p + "linear1.bias")->w.data, f1.data, T, D, 4 * D);
                QLAUNCH(kernel_gelu_fwd, dim3(div_ceil(T * 4 * D, 64)), dim3(64), f1.data, g1.data, T * 4 * D);
            }
            // MLP branch: dMLP = G + LN2_bwd(G)
            QLAUNCH(kernel_dense_gemm_backward_dw_db_fdot2, dim3(div_ceil(D * 4 * D, 64)), dim3(64),
                       g1.data, G.data, head.get(p + "linear2.weight")->g.data, head.get(p + "linear2.bias")->g.data, T, 4 * D, D);
            QLAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(4 * D, 32), T), dim3(32, 1),
                       G.data, head.get(p + "linear2.weight")->w.data, g1.data, T, 4 * D, D);
            QLAUNCH(kernel_gelu_bwd, dim3(div_ceil(T * 4 * D, 64)), dim3(64), g1.data, f1.data, g1.data, T * 4 * D);
            QLAUNCH(kernel_dense_gemm_backward_dw_db_fdot2, dim3(div_ceil(4 * D * D, 64)), dim3(64),
                       xn2.data, g1.data, head.get(p + "linear1.weight")->g.data, head.get(p + "linear1.bias")->g.data, T, D, 4 * D);
            QLAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(D, 32), T), dim3(32, 1),
                       g1.data, head.get(p + "linear1.weight")->w.data, dxn2.data, T, D, 4 * D);
            // norm2 backward reads the layer's norm2 INPUT, saved before the
            // in-place residual add clobbered out_r in forward
            QLAUNCH(kernel_layernorm_bwd_dx, dim3(T, 1), dim3(64), dxn2.data,
                       (l == 0) ? n2in_a.data : n2in_b.data, head.get(p + "norm2.weight")->w.data,
                       m2, r2, tmpA.data, T, D);
            QLAUNCH(kernel_layernorm_bwd_wb, dim3(div_ceil(D, 64)), dim3(64),
                       dxn2.data, (l == 0) ? n2in_a.data : n2in_b.data, m2, r2,
                       head.get(p + "norm2.weight")->g.data, head.get(p + "norm2.bias")->g.data, T, D);
            // tmpA = dL/d(layer output 1) = G + LN2_bwd_dx(G)
            QLAUNCH(kernel_vector_add, dim3(div_ceil(T * D, 64)), dim3(64), tmpA.data, tmpA.data, G.data, T * D);
            // attention branch (attnp also fed out1 residually -> its upstream
            // grad is dL/dout1 = tmpA, NOT the layer-output grad G)
            QLAUNCH(kernel_dense_gemm_backward_dw_db_fdot2, dim3(div_ceil(D * D, 64)), dim3(64),
                       attn.data, tmpA.data, head.get(p + "self_attn.out_proj.weight")->g.data,
                       head.get(p + "self_attn.out_proj.bias")->g.data, T, D, D);
            QLAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(D, 32), T), dim3(32, 1),
                       tmpA.data, head.get(p + "self_attn.out_proj.weight")->w.data, dattn.data, T, D, D);
            hipMemsetAsync(dqkv.data, 0, dqkv.bytes(), compute_stream);  // v1.5.4 (Q10 rule 3)
            for (int b = 0; b < B; ++b) {
                int L = cu[b + 1] - cu[b];
                if (L <= 1) continue;
                const float* dout = dattn.data + int64_t(cu[b]) * D;
                const float* qkvb = qkv.data + int64_t(cu[b]) * 3 * D;
                float* dqkvb = dqkv.data + int64_t(cu[b]) * 3 * D;
                float* Drowb = Drow.data + int64_t(cu[b]) * H_q;
                const float* Mrowb = Mrow.data + int64_t(cu[b]) * H_q;
                const float* Srowb = Srow.data + int64_t(cu[b]) * H_q;
                dim3 g(L, H_q);
                QLAUNCH(kernel_head_mha_bwd_D, dim3(g), dim3(64),dout, qkvb, Drowb, Mrowb, Srowb, L, H_q, Dh);
                QLAUNCH(kernel_head_mha_bwd_dq, dim3(g), dim3(64),dout, qkvb, Drowb, Mrowb, Srowb, dqkvb, L, H_q, Dh);
                QLAUNCH(kernel_head_mha_bwd_dk, dim3(g), dim3(64),dout, qkvb, Drowb, Mrowb, Srowb, dqkvb, L, H_q, Dh);
                QLAUNCH(kernel_head_mha_bwd_dv, dim3(g), dim3(64),dout, qkvb, Mrowb, Srowb, dqkvb, L, H_q, Dh);
            }
            QLAUNCH(kernel_dense_gemm_backward_dw_db_fdot2, dim3(div_ceil(3 * D * D, 64)), dim3(64),
                       xn1.data, dqkv.data, head.get(p + "self_attn.in_proj.weight")->g.data,
                       head.get(p + "self_attn.in_proj.bias")->g.data, T, D, 3 * D);
            QLAUNCH(kernel_dense_gemm_backward_dx_fdot2, dim3(div_ceil(3 * D, 32), T), dim3(32, 1),
                       dqkv.data, head.get(p + "self_attn.in_proj.weight")->w.data, dxn1.data, T, D, 3 * D);
            QLAUNCH(kernel_layernorm_bwd_dx, dim3(T, 1), dim3(64), dxn1.data, attn_in,
                       head.get(p + "norm1.weight")->w.data, lnm1, lnrl, tmpB.data, T, D);
            QLAUNCH(kernel_layernorm_bwd_wb, dim3(div_ceil(D, 64)), dim3(64),
                       dxn1.data, attn_in, lnm1, lnrl, head.get(p + "norm1.weight")->g.data, head.get(p + "norm1.bias")->g.data, T, D);
            // G(next input) = dL/dout1 (= tmpA, already includes the residual G)
            //                + dATTN-input path (tmpB); adding G again here
            //                double-counted the layer-output grad
            QLAUNCH(kernel_vector_copy, dim3(div_ceil(T * D, 64)), dim3(64), G.data, tmpA.data, T * D);
            QLAUNCH(kernel_vector_add, dim3(div_ceil(T * D, 64)), dim3(64), G.data, G.data, tmpB.data, T * D);
        }
        QLAUNCH(kernel_type_emb_bwd, dim3(div_ceil(D, 64)), dim3(64),G.data, d_tqt.data, head.get("type_emb.weight")->g.data, T, D);
        if (getenv("V14DBG")) fprintf(stderr, "[dbg] backward done\n");
        if (apply_update) {
            for (auto& p : head.params)
                launch_adamw_step_fp32(p.w.data, p.g.data, p.m.data, p.v.data,
                                       p.rows * p.cols, cli.lr, 0.9f, 0.999f, 1e-8f, 0.01f, global_step, 1.0f,
                                       compute_stream);
        }
        return met.loss;
    };

    // ---- training state + checkpointing -------------------------------------------
    int start_epoch = 0, start_batch = 0;
    std::filesystem::create_directories(cli.out_dir);
    auto save_head_ckpt = [&](const std::string& path, int epoch, int batch_idx) {
        std::vector<StWriterTensor> wt;
        std::vector<std::vector<float>> keepalive;
        for (auto& p : head.params) {
            for (int which = 0; which < 4; ++which) {
                DeviceBuffer<float>* buf = which == 0 ? &p.w : which == 1 ? &p.g : which == 2 ? &p.m : &p.v;
                std::vector<float> h(size_t(p.rows) * p.cols);
                hipMemcpy(h.data(), buf->data, h.size() * 4, hipMemcpyDeviceToHost);
                std::string suffix = which == 0 ? "" : (which == 1 ? ".__g__" : which == 2 ? ".__m__" : ".__v__");
                wt.push_back({p.name + suffix, "F32", size_t(p.rows), size_t(p.cols), h.data()});
                keepalive.push_back(std::move(h));
            }
        }
        std::vector<float> meta = {float(epoch), float(batch_idx), float(global_step)};
        wt.push_back({"__meta__", "F32", 3, 1, meta.data()});
        keepalive.push_back(std::move(meta));
        if (!write_safetensors_from(path, wt)) std::cerr << "[queue] ckpt write FAILED: " << path << "\n";
    };
    if (!cli.resume_path.empty()) {
        std::vector<StTensorInfo> ts;
        uint64_t base;
        if (!parse_safetensors_header(cli.resume_path.c_str(), ts, base)) { std::cerr << "[queue] resume unreadable\n"; return 2; }
        std::ifstream rf(cli.resume_path, std::ios::binary);
        std::vector<float> h;
        for (auto& p : head.params) {
            auto rd = [&](const std::string& n, DeviceBuffer<float>& buf, int n_elem) {
                for (auto& t : ts) if (t.name == n) {
                    read_st_tensor_fp32(rf, base, t, h);
                    hipMemcpy(buf.data, h.data(), 4 * n_elem, hipMemcpyHostToDevice);
                    return true;
                }
                return false;
            };
            if (!rd(p.name, p.w, p.rows * p.cols)) { std::cerr << "[queue] resume missing " << p.name << "\n"; return 2; }
            rd(p.name + ".__g__", p.g, p.rows * p.cols);
            rd(p.name + ".__m__", p.m, p.rows * p.cols);
            rd(p.name + ".__v__", p.v, p.rows * p.cols);
        }
        for (auto& t : ts) if (t.name == "__meta__") {
            read_st_tensor_fp32(rf, base, t, h);
            start_epoch = int(h[0]); start_batch = int(h[1]); global_step = int(h[2]);
        }
        std::cout << "[queue] resumed epoch=" << start_epoch << " batch=" << start_batch << " step=" << global_step << "\n";
    }
    std::vector<std::string> rolling;
    auto maybe_rolling = [&](int epoch, int batch_idx) {
        if (cli.ckpt_every <= 0 || global_step % cli.ckpt_every != 0) return;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s/ckpt_e%03d_b%05d.safetensors", cli.out_dir.c_str(), epoch, batch_idx);
        save_head_ckpt(buf, epoch, batch_idx);
        rolling.push_back(buf);
        while (int(rolling.size()) > std::max(1, cli.keep_last)) {
            std::remove(rolling.front().c_str());
            rolling.erase(rolling.begin());
        }
    };

    // ---- train -----------------------------------------------------------------------
    for (int epoch = start_epoch; epoch < cli.epochs; ++epoch) {
        int b0 = (epoch == start_epoch) ? start_batch : 0;
        float loss_acc = 0.f;
        int loss_n = 0;
        int epoch_steps = 0;
        const int K = cli.grad_accum;
        long long streamed_at_0 = (long long)gpu_staging.total_streamed_bytes;
        auto t_step0 = std::chrono::steady_clock::now();
        for (int bi = b0; bi < int(batches.size()); ) {
            const int g_end = std::min(int(batches.size()), bi + K);
            ++global_step;
            ++epoch_steps;
            float loss;
            if (K == 1) {
                // legacy single-batch path kept verbatim (bit-identity with v1.5.2)
                loss = run_batch(train, batches[bi], true, nullptr);
                hipDeviceSynchronize();  // v1.5.2 (Q10): one sync per step — shallow AQL queue
            } else {
                // v1.5.3 (Q4): K micro-batches per AdamW step. Unnormalized loss
                // sums; gradients scale once by 1/ΣN_valid (questions) at the
                // step — never a mean of per-microbatch means, which would bias
                // toward micro-batches with fewer valid option markers.
                long long nq_sum = 0;
                float loss_sum = 0.f;
                for (auto& p : head.params) zero_device_buffer_in_stream(p.g, compute_stream);
                for (int k = bi; k < g_end; ++k)
                    loss_sum += run_batch(train, batches[k], true, nullptr,
                                          /*apply_update=*/false, /*grad_denom=*/1.0f, &nq_sum);
                TRAINER_RT_ASSERT(nq_sum > 0, "grad-accum group at batch %d has zero questions", bi);
                const float denom = static_cast<float>(nq_sum);
                for (auto& p : head.params)
                    launch_adamw_step_fp32(p.w.data, p.g.data, p.m.data, p.v.data,
                                           p.rows * p.cols, cli.lr, 0.9f, 0.999f, 1e-8f, 0.01f,
                                           global_step, 1.0f / denom, compute_stream);
                hipDeviceSynchronize();
                loss = loss_sum / denom;
            }
            loss_acc += loss;
            ++loss_n;
            maybe_rolling(epoch, g_end);
            bi = g_end;
            if (loss_n == 10) {  // v1.5.4: 10 (was 25) so sub-25-batch epochs emit throughput lines
                double el = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t_step0).count();
                long long streamed_now = (long long)gpu_staging.total_streamed_bytes - streamed_at_0;
                std::cout << "[queue] e" << epoch << " b" << g_end - 1 << "/" << batches.size()
                          << " step " << global_step << " loss " << loss_acc / loss_n
                          << " | " << double(epoch_steps) / el << " steps/s";
                if (streamed_now > 0)
                    std::cout << " | " << (streamed_now >> 20) << " MiB streamed ("
                              << (streamed_now / std::max(1, global_step)) << " B/step avg)";
                std::cout << std::endl;
                loss_acc = 0.f;
                loss_n = 0;
            }
        }
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s/head-ep%02d.safetensors", cli.out_dir.c_str(), epoch + 1);
        save_head_ckpt(buf, epoch + 1, 0);
        std::cout << "[queue] epoch " << (epoch + 1) << "/" << cli.epochs << " snapshot " << buf << std::endl;
    }

    // ---- validation + temperature fit --------------------------------------------------
    LayaTemperatureTable table;
    if (has_val) {
        std::vector<float> all_scores;
        std::vector<int> all_cu(1, 0), all_gold, all_qt;
        float nll = 0.f;
        int nq = 0, nok = 0;
        for (auto& sp : make_batches(val)) {
            std::vector<float> sc;
            run_batch(val, sp, false, &sc);
            std::vector<int> cu, tqt, gp_, gv, qt, ocu;
            build_meta(val, sp, cu, tqt, gp_, gv, qt, ocu);
            for (int i = 0; i < int(gv.size()); ++i) {
                int m0 = ocu[i], m1 = ocu[i + 1];
                float mx = -3e30f;
                int am = m0;
                for (int k = m0; k < m1; ++k) if (sc[k] > mx) { mx = sc[k]; am = k; }
                nok += ((am - m0) == gv[i]);
                float lse = 0.f;
                for (int k = m0; k < m1; ++k) lse += std::exp(sc[k] - mx);
                nll -= sc[m0 + gv[i]] - mx - std::log(lse + 1e-12f);
                ++nq;
                for (int k = m0; k < m1; ++k) {
                    all_scores.push_back(sc[k]);
                    all_cu.push_back(all_cu.back() + 1);
                }
                all_gold.push_back(gv[i]);
                all_qt.push_back(qt[i]);
            }
        }
        if (nq > 0)
            fit_laya_temperature_table(all_scores.data(), all_cu.data(), all_gold.data(), all_qt.data(), nq, table);
        std::cout << "[queue] val NLL " << nll / std::max(1, nq) << " acc " << float(nok) / std::max(1, nq)
                  << " (" << nok << "/" << nq << ")\n";
        std::cout << "[queue] temps: choice:2 " << table.bucket_temps[0] << " | choice:3-5 " << table.bucket_temps[1]
                  << " | choice:6+ " << table.bucket_temps[2] << " | score:3-5 " << table.bucket_temps[3]
                  << " | noul:2 " << table.bucket_temps[4] << std::endl;
    }

    // ---- final export (RLAgent-compatible model dir) ------------------------------------
    {
        std::string out_st = cli.out_dir + "/model.safetensors";
        std::vector<StWriterTensor> wt;
        std::vector<std::vector<uint16_t>> keep;
        for (auto& p : head.params) {
            std::vector<float> h(size_t(p.rows) * p.cols);
            hipMemcpy(h.data(), p.w.data, h.size() * 4, hipMemcpyDeviceToHost);
            std::vector<uint16_t> h16(h.size());
            for (size_t i = 0; i < h.size(); ++i) h16[i] = fp32_to_fp16(h[i]);
            keep.push_back(std::move(h16));
            wt.push_back({p.name, "F16", size_t(p.rows), size_t(p.cols), keep.back().data()});
        }
        std::vector<float> bt_(table.bucket_temps, table.bucket_temps + LAYA_NUM_CALIB_BUCKETS);
        auto avg = [&](std::initializer_list<int> ix) { float s = 0; for (int i : ix) s += bt_[i]; return s / int(ix.size()); };
        float tq[3] = {avg({0, 1, 2}), bt_[3], bt_[4]};
        std::vector<uint16_t> t16(3);
        for (int i = 0; i < 3; ++i) t16[i] = fp32_to_fp16(tq[i]);
        keep.push_back(t16);
        wt.push_back({"temperature", "F16", 3, 1, keep.back().data()});

        // passthrough tensors (encoder.* + act_head.*) copied byte-identical
        std::vector<const StTensorInfo*> pass;
        for (auto& t : tensors)
            if (t.name.rfind("encoder.", 0) == 0 || t.name.rfind("act_head.", 0) == 0) pass.push_back(&t);
        uint64_t off = 0;
        std::string hdr = "{";
        char b[512];
        for (auto* t : pass) {
            uint64_t bytes = t->off_end - t->off_begin;
            std::snprintf(b, sizeof(b), "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%zu,%zu],\"data_offsets\":[%llu,%llu]}",
                          hdr.size() > 1 ? "," : "", t->name.c_str(), t->dtype.c_str(), t->shape0, t->shape1,
                          (unsigned long long)off, (unsigned long long)(off + bytes));
            hdr += b;
            off += bytes;
        }
        for (auto& w : wt) {
            uint64_t bytes = uint64_t(w.r) * w.c * 2;
            std::snprintf(b, sizeof(b), "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%zu,%zu],\"data_offsets\":[%llu,%llu]}",
                          hdr.size() > 1 ? "," : "", w.name.c_str(), w.dtype.c_str(), w.r, w.c,
                          (unsigned long long)off, (unsigned long long)(off + bytes));
            hdr += b;
            off += bytes;
        }
        hdr += "}";
        while (hdr.size() % 8 != 0) hdr += " ";
        uint64_t hlen = hdr.size();
        std::ofstream of(out_st, std::ios::binary);
        if (!of) { std::cerr << "[queue] cannot write " << out_st << "\n"; return 2; }
        of.write(reinterpret_cast<const char*>(&hlen), 8);
        of.write(hdr.data(), std::streamsize(hdr.size()));
        std::vector<char> raw;
        for (auto* t : pass) {
            uint64_t bytes = t->off_end - t->off_begin;
            raw.resize(bytes);
            wf.clear();
            wf.seekg(std::streamoff(data_base + t->off_begin));
            wf.read(raw.data(), std::streamsize(bytes));
            of.write(raw.data(), std::streamsize(bytes));
        }
        for (auto& w : wt) {
            uint64_t bytes = uint64_t(w.r) * w.c * 2;
            of.write(reinterpret_cast<const char*>(w.data), std::streamsize(bytes));
        }
        of.close();
        std::cout << "[queue] export " << out_st << "\n";
    }
    {
        std::filesystem::path wdir = std::filesystem::path(cli.weights_path).parent_path();
        std::error_code ec;
        std::filesystem::copy(wdir / "tokenizer", std::filesystem::path(cli.out_dir) / "tokenizer",
                              std::filesystem::copy_options::recursive, ec);
        std::ifstream cf(wdir / "rl_agent_config.json", std::ios::binary);
        std::string cfg((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
        auto pos = cfg.find("\"temperature_by_options\"");
        if (pos != std::string::npos) {
            auto ob = cfg.find('{', pos);
            auto cb = cfg.find('}', ob);
            std::string nw = "\"temperature_by_options\": {\"choice:2\": " + std::to_string(table.bucket_temps[0]) +
                             ", \"choice:3-5\": " + std::to_string(table.bucket_temps[1]) +
                             ", \"choice:6+\": " + std::to_string(table.bucket_temps[2]) +
                             ", \"score:3-5\": " + std::to_string(table.bucket_temps[3]) +
                             ", \"noul:2\": " + std::to_string(table.bucket_temps[4]) + "}";
            cfg = cfg.substr(0, pos) + nw + cfg.substr(cb + 1);
        }
        std::ofstream of(std::filesystem::path(cli.out_dir) / "rl_agent_config.json", std::ios::binary);
        of.write(cfg.data(), std::streamsize(cfg.size()));
        std::cout << "[queue] rl_agent_config.json + tokenizer exported\n";
    }
    std::cout << "[queue] DONE epochs=" << cli.epochs << " steps=" << global_step << "\n";
    hipDeviceSynchronize();  // v1.5.2 (Q10): deterministic teardown before frees
    // v1.5.4 (Q10 rule 6/Q5): async opt-in only — retire copy_stream DMA,
    // then destroy events/streams explicitly so no unretired SDMA/AQL packets
    // overlap the hipFree/hipHostFree in the destructors below. The
    // zero-stream default has nothing to destroy.
    if (q_async) {
        hipStreamSynchronize(copy_stream);
        for (int i = 0; i < 2; ++i) { hipEventDestroy(ev_h2d_done[i]); hipEventDestroy(ev_comp_done[i]); }
        hipEventDestroy(ev_upload);
        if (copy_stream != compute_stream) hipStreamDestroy(copy_stream);
        hipStreamDestroy(compute_stream);
    }
    if (gpu_staging.h_bounce) hipHostFree(gpu_staging.h_bounce);
    if (gpu_staging.h_packed) {
        if (gpu_staging.h_packed_pinned) hipHostFree(gpu_staging.h_packed);
        else std::free(gpu_staging.h_packed);
    }
    return 0;
}
