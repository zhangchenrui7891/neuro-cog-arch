# Neuro-Cognitive Architecture (C++20 / OOP)

A distributed, hierarchical, dynamically collaborating C++20 cognitive architecture with 16 trainable modules (CNN + LIF Spiking + STDP, Sparse MoE, Shared-Weight Recursive Transformer, Global Workspace, SN/DMN/CEN tri-network control, Hippocampal Sleep Replay + EWC, Latent World Model, Predictive Coding, and Metacognitive Monitor).

## Build & Run
```bash
cmake -S . -B build
cmake --build build -j2
./build/neuro_cog_arch --epochs 32 --steps 100 --seeds 5 --out results_cloud
```
