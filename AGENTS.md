# AGENTS.md

本文件是本仓库的长期开发规范。后续所有代码生成、重构、测试、文档和实验记录都必须遵守本文件。

## Project

- Name: VLM-Augmented Pedestrian-Aware Navigation for Embodied Agents
- Goal: build a multimodal navigation system for embodied mobile robots that closes the loop across video pedestrian detection, multi-object tracking, BEV coordinate mapping, short-term trajectory prediction, VLM risk reasoning, and dynamic obstacle-aware planning.
- Target machine: MacBook with Apple M4 chip, Apple Silicon arm64.
- Development priority: make the MVP closed loop runnable first, then improve model quality and performance incrementally.

## Hard Constraints

1. Do not use CUDA.
2. PyTorch device selection must use exactly this pattern:

   ```python
   device = "mps" if torch.backends.mps.is_available() else "cpu"
   ```

3. All training and inference code must run on macOS Apple Silicon.
4. Do not depend on Linux-only or NVIDIA-only packages.
5. If a dependency may be unstable on Mac M4, provide a fallback implementation or a clearly documented degraded mode.
6. All code must be modular, testable, and runnable.
7. Do not fabricate experimental results.
8. Any metrics shown in `README.md`, reports, demos, or comments must come from actual command output.
9. Every module must provide a minimal runnable command.
10. Prefer simple, reliable baselines before complex models.

## Python And Runtime

- Use Python 3.11.
- Use type hints for public functions, class methods, dataclasses, and script entry points.
- Use `pathlib.Path` for filesystem paths.
- Use `argparse` for scripts and command-line entry points.
- Use `logging` or `rich` for key progress, warnings, and result summaries.
- Every core module must include a docstring explaining its role in the navigation pipeline.
- Keep code compatible with CPU fallback even when MPS is available.
- Avoid hidden global state. Pass configuration, paths, model names, and thresholds explicitly.

## Dependency Policy

- Prefer dependencies that install cleanly on macOS arm64 through `pip`.
- Allowed core stack includes PyTorch, torchvision, torchaudio, ultralytics, OpenCV, NumPy, pandas, matplotlib, SciPy, scikit-learn, PyYAML, tqdm, rich, pytest, and ruff.
- Do not add packages that require CUDA, TensorRT, NVIDIA drivers, ROS-only Linux workflows, or Linux-specific system libraries unless there is a Mac-compatible fallback and the fallback is the default.
- Before adding a new dependency, check whether the same result can be achieved with the existing stack.
- If a package has known Apple Silicon instability, isolate it behind an interface and provide a pure Python, NumPy, OpenCV, or PyTorch fallback.

## Architecture Expectations

Design the project as composable modules with clear inputs and outputs:

- Detection: video/image pedestrian detection.
- Tracking: multi-object association and stable track IDs.
- Mapping: homography and BEV coordinate conversion.
- Prediction: short-horizon pedestrian trajectory forecasting.
- VLM reasoning: scene-level and agent-level risk interpretation.
- Planning: dynamic costmap generation and A* path planning.
- Integration: end-to-end pipeline orchestration and artifact export.

Each module should expose:

- A Python API suitable for tests and integration.
- A minimal CLI command using `argparse`.
- Typed input and output data structures where useful.
- Deterministic behavior when given fixed seeds or fixed input artifacts.
- Small sample or synthetic tests where real data is unavailable.

## Project Stages

Use these stages as the development roadmap:

1. Stage 1: project skeleton
2. Stage 2: YOLO pedestrian detection
3. Stage 3: tracking and trajectory export
4. Stage 4: homography and BEV mapping
5. Stage 5: trajectory prediction baseline
6. Stage 6: CNN / Transformer predictor
7. Stage 7: VLM risk reasoning
8. Stage 8: dynamic costmap and A* planning
9. Stage 9: full pipeline integration
10. Stage 10: README, demo, report, resume bullets

Do not skip the MVP path in favor of model complexity. Complex predictors, richer VLM prompts, and planning optimizations should be added only after the earlier runnable stages are in place.

## Code Style

- Keep functions small and purpose-specific.
- Prefer dataclasses or typed dictionaries for structured records such as detections, tracks, BEV points, predicted trajectories, risk labels, and planned paths.
- Use explicit names for coordinate frames, for example `image_xy`, `bev_xy`, `world_xy`, `frame_index`, and `track_id`.
- Validate shapes and units at module boundaries.
- Keep notebooks optional. Core functionality must live in importable Python modules and runnable scripts.
- Avoid hardcoded absolute paths. Accept paths through CLI arguments or config files.
- Keep generated outputs under an ignored output directory such as `outputs/`, `runs/`, or `artifacts/`.

## Testing And Verification

After every code change, provide:

- The command used to run the relevant module.
- The command used to run tests or static checks.
- Any important output paths.
- Any limitations or fallbacks used.

Preferred checks:

```bash
python -m pytest
python -m ruff check .
```

When adding a module, include at least one minimal test covering its core behavior. For model-heavy modules, tests may use synthetic data or tiny fixtures so they run quickly on CPU.

## Experiment And Metrics Rules

- Never invent accuracy, FPS, ADE/FDE, success rate, collision rate, or runtime numbers.
- README metrics must include the exact command that produced them or point to a committed output artifact.
- If a result has not been run, write `not yet evaluated` instead of estimating.
- Keep raw outputs or summaries in a reproducible location when reporting numbers.
- Distinguish qualitative demo observations from quantitative metrics.

## README And Documentation

Documentation should stay honest and runnable:

- Include setup instructions for macOS Apple Silicon.
- Include one minimal command per module.
- Include one end-to-end MVP command once Stage 9 exists.
- Clearly label optional dependencies and fallbacks.
- Do not present planned features as completed.
- Keep resume bullets grounded in implemented functionality and actual measured results.

## Implementation Notes For Future Agents

- Inspect the existing code before editing.
- Preserve user changes and unrelated worktree changes.
- Make scoped changes that match the current stage.
- Prefer simple interfaces that can survive later model swaps.
- Keep the closed-loop data contract stable: detections -> tracks -> BEV trajectories -> predictions -> risk -> costmap -> path.
- If blocked by missing data, create small synthetic fixtures rather than fabricating real experiment results.
- If a dependency or model cannot run on Apple Silicon, implement a fallback and document the tradeoff.
