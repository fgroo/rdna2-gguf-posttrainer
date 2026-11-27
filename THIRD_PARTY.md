# Third-party notices

The project's own code is licensed under the MIT License (see `LICENSE`).

## GGUF / ggml / llama.cpp

The quantization block layouts `Q4_0`, `Q8_0`, `Q8_1` and `Q4_K` follow the
conventions of the GGUF model-file format popularized by ggml and llama.cpp
(<https://github.com/ggml-org/ggml>, MIT License). No source files from those
projects are included here. The `IQ3_XXS` and `IQ1_S` encoders and decoders
are independent implementations with their own codebooks and are not
bit-compatible with ggml's i-quant tables.

## ROCm / HIP

The GPU build compiles against the HIP headers of an AMD ROCm installation.
ROCm is not redistributed with this repository.

## Reference values

Some self-test gates compare against reference values that were produced
once with PyTorch and are stored as constants. PyTorch itself is not needed
to build or run the program.
