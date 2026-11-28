// ---------------------------------------------------------------------------
// Command line
// Option struct and parser shared by all modes.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

struct TrainerCLIOptions {
    std::string desc_path     = "served_model_runtime.model_desc";
    std::string resume_path   = "";
    std::string rtok_path     = "";
    std::string val_rtok_path = "";
    std::string weights_path  = "";
    std::string out_dir       = "native_out";
    int         ckpt_every    = 4;
    int         keep_last     = 2;
    int         epochs        = 6;
    int         batch_tokens  = 4096;
    int         batch_tokens_cap = 32768;  // v1.5.3 (Q3): --batch-tokens-cap; >32768 rejected (grid-y audit F3)
    int         grad_accum    = 1;         // v1.5.3 (Q4): micro-batches per optimizer step
    bool        force_streaming = false;   // v1.5.4: --force-streaming (argv twin of TRAINER_FORCE_STREAMING)
    float       lr            = 6e-4f;

    // PART 9: low-rank predictor-head training
    bool        part9_mode      = false;
    std::string part9_warmstart = "";
    std::string part9_router    = "";
    std::string part9_moe       = "";
    int         part9_rank      = 64;
    int         part9_epochs    = 6;
    std::string part9_out       = "best-predictor-lowrank-f16.npz";

    void parse(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            // PART 9: low-rank predictor-head training
            if (arg == "--predictor-train") { part9_mode = true; continue; }
            if (arg == "--warmstart" && i + 1 < argc) { part9_warmstart = argv[++i]; continue; }
            if (arg == "--router-trace" && i + 1 < argc) { part9_router = argv[++i]; continue; }
            if (arg == "--moe-trace" && i + 1 < argc) { part9_moe = argv[++i]; continue; }
            if (arg == "--rank9" && i + 1 < argc) { part9_rank = std::atoi(argv[++i]); continue; }
            if (arg == "--epochs9" && i + 1 < argc) { part9_epochs = std::atoi(argv[++i]); continue; }
            if (arg == "--out9" && i + 1 < argc) { part9_out = argv[++i]; continue; }

            if (arg == "--ckpt-every" && i + 1 < argc) {
                ckpt_every = std::stoi(argv[++i]);
            } else if (arg == "--keep-last" && i + 1 < argc) {
                keep_last = std::stoi(argv[++i]);
            } else if (arg == "--resume" && i + 1 < argc) {
                resume_path = argv[++i];
            } else if (arg == "--desc" && i + 1 < argc) {
                desc_path = argv[++i];
            } else if (arg == "--rtok" && i + 1 < argc) {
                rtok_path = argv[++i];
            } else if (arg == "--val-rtok" && i + 1 < argc) {
                val_rtok_path = argv[++i];
            } else if (arg == "--weights" && i + 1 < argc) {
                weights_path = argv[++i];
            } else if (arg == "--out" && i + 1 < argc) {
                out_dir = argv[++i];
            } else if (arg == "--epochs" && i + 1 < argc) {
                epochs = std::stoi(argv[++i]);
            } else if (arg == "--batch-tokens" && i + 1 < argc) {
                batch_tokens = std::stoi(argv[++i]);
            } else if (arg == "--batch-tokens-cap" && i + 1 < argc) {
                batch_tokens_cap = std::stoi(argv[++i]);
                if (batch_tokens_cap > 32768) {
                    std::cerr << "[queue] --batch-tokens-cap " << batch_tokens_cap
                              << " rejected: grid-y launch limit caps BT at 32768 "
                              << "(kernel grid.y limit is 65535; 32768 is the audited ceiling)\n";
                    exit(2);
                }
            } else if (arg == "--grad-accum" && i + 1 < argc) {
                grad_accum = std::stoi(argv[++i]);
                if (grad_accum < 1) {
                    std::cerr << "[queue] --grad-accum must be >= 1 (got " << grad_accum << ")\n";
                    exit(2);
                }
            } else if (arg == "--force-streaming") {
                force_streaming = true;
            } else if (arg == "--lr" && i + 1 < argc) {
                lr = std::stof(argv[++i]);
            } else if (!arg.empty() && arg[0] != '-') {
                desc_path = arg;   // bare positional = model description
            } else if (arg == "-h" || arg == "--help") {
                std::cout <<
                    "usage: rdna2-gguf-posttrainer [MODE]\n"
                    "  <model-desc>                          run the gate suite (PARTs 1-9)\n"
                    "  --weights F --rtok F [--val-rtok F]   queue mode (trains the decision head)\n"
                    "  --predictor-train ...                 routing-predictor head training\n"
                    "options: --desc F --out D --epochs N --lr F --batch-tokens T\n"
                    "         --batch-tokens-cap N --grad-accum K --ckpt-every N --keep-last N\n"
                    "         --resume F --force-streaming\n";
                std::exit(0);
            } else {
                std::cerr << "error: unknown option '" << arg << "' (run with --help)\n";
                std::exit(2);
            }
        }
    }
};
