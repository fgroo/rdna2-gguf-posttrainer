// ---------------------------------------------------------------------------
// rdna2-gguf-posttrainer — entry point: parse the command line, pick a mode.
// ---------------------------------------------------------------------------
#include "rdna2_posttrainer.h"
#include "selftest/gate_suite.h"

int main(int argc, char** argv) {
    // Before any OpenMP region initializes: make OMP workers sleep immediately
    // after a parallel region instead of spinning (~200ms default). Spinning
    // workers steal cycles from the main thread and can inflate the
    // microsecond-scale PART 9 validation latency p50 ~100x, flaking the gate.
    setenv("KMP_BLOCKTIME", "0", 1);
    TrainerCLIOptions cli;
    cli.parse(argc, argv);
    if (cli.part9_mode) {
        return run_part9_predictor_pipeline(cli) ? 0 : 1;
    }
    if (!cli.rtok_path.empty()) {
        g_train_alloc_vram = true;
        return run_laya_queue_mode(cli);
    }
    return run_gate_suite(cli);
}
