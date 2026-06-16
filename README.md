# VLM-Augmented Pedestrian-Aware Navigation for Embodied Agents

面向具身智能移动机器人的多模态行人感知导航 MVP。系统从输入视频出发，串联行人检测、多目标跟踪、BEV 坐标映射、轨迹预测、VLM 风险判断和动态 A* 避障规划，最终生成可审计的 demo 视频与 JSON/CSV 结果。

## 项目目标

本项目希望构建一个端到端闭环：

```text
video
-> YOLO pedestrian detection
-> SimpleIoUTracker tracking
-> homography / BEV mapping
-> trajectory prediction
-> VLM risk reasoning
-> dynamic costmap + A* planning
-> final demo video
```

当前重点是保证 MVP 闭环稳定跑通，便于课程项目、报告、简历和面试展示。模型效果优化、真实 VLM 接入、真实机器人/仿真器接入应在闭环可复现后逐步推进。

## 开发环境

目标开发机器：

- MacBook with Apple M4 chip
- Apple Silicon arm64
- macOS
- Python 3.11

重要限制：

- 不使用 CUDA。
- PyTorch 设备选择必须遵循：

```python
device = "mps" if torch.backends.mps.is_available() else "cpu"
```

- 所有训练和推理代码必须兼容 macOS Apple Silicon。
- 不依赖 Linux-only 或 NVIDIA-only 包。
- 如果 MPS 在某些算子上不稳定，请使用 `--device cpu` 回退。
- README 或报告中的指标必须来自实际运行输出，不允许编造实验结果。

## 安装

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

检查代码质量与测试：

```bash
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
```

## 目录结构

```text
configs/                 # 各阶段配置
data/                    # 原始、处理后、样例数据目录
outputs/                 # 运行产物，默认不提交
reports/                 # 项目报告与风险输出占位目录
scripts/                 # 可执行 CLI
src/                     # 核心模块
tests/                   # 单元测试
```

## Stage 2：YOLO 行人检测

```bash
python scripts/run_detection.py \
  --video data/samples/test.mp4 \
  --output-video outputs/videos/detection_result.mp4 \
  --output-csv outputs/predictions/detections.csv \
  --model yolov8n.pt \
  --device auto
```

输出：

- `outputs/videos/detection_result.mp4`
- `outputs/predictions/detections.csv`

检测阶段只保留 COCO `person` 类别。如果 `mps` 推理失败，可改用：

```bash
python scripts/run_detection.py --video data/samples/test.mp4 --device cpu
```

## Stage 3：跟踪与轨迹导出

```bash
python scripts/run_tracking.py \
  --detections outputs/predictions/detections.csv \
  --video data/samples/test.mp4
```

输出：

- `outputs/videos/tracking_result.mp4`
- `outputs/predictions/trajectories.csv`
- `outputs/predictions/trajectories.json`

当前默认跟踪器是 `SimpleIoUTracker`，不需要复杂额外依赖，适合作为 Mac M4 fallback。后续可以接入 ByteTrack，但应保留该 fallback。

## Stage 4：Homography 与 BEV 映射

```bash
python scripts/run_bev_mapping.py \
  --trajectories outputs/predictions/trajectories.csv \
  --config configs/calibration.yaml
```

输出：

- `outputs/predictions/trajectories_bev.csv`
- `outputs/figures/bev_trajectories.png`
- `outputs/videos/bev_trajectories.mp4`
- `outputs/logs/bev_audit.json`

BEV 坐标审计与过滤：

```bash
python scripts/run_bev_mapping.py \
  --trajectories outputs/predictions/trajectories.csv \
  --config configs/calibration.yaml \
  --drop-out-of-bounds \
  --x-min -12 --x-max 12 \
  --y-min -1 --y-max 55
```

注意：`configs/calibration.yaml` 中的 toy calibration 只用于跑通 pipeline。正式实验必须采集真实场景标定点，否则 BEV 坐标尺度、ADE/FDE、风险距离和规划结果都不能被解释为真实物理性能。

## Stage 5-6：轨迹预测

Constant Velocity baseline：

```bash
python scripts/evaluate_predictor.py \
  --input outputs/predictions/trajectories_bev_filtered.csv \
  --method constant_velocity \
  --eval-split val \
  --split-mode track_id
```

CNN：

```bash
python scripts/train_predictor.py \
  --input outputs/predictions/trajectories_bev_filtered.csv \
  --model cnn \
  --split-mode track_id
```

Transformer：

```bash
python scripts/train_predictor.py \
  --input outputs/predictions/trajectories_bev_filtered.csv \
  --model transformer \
  --split-mode track_id
```

关键约束：

- 输入 shape 为 `[batch, obs_len, 2]`
- 输出 shape 为 `[batch, pred_len, 2]`
- 默认使用 `track_id` split，避免同一行人轨迹同时出现在 train/val
- `constant_velocity`、`cnn`、`transformer` 可以在同一 split 上公平比较
- checkpoint 保存 best model，并记录 split、normalizer、模型配置与 early stopping 信息

## Stage 7 / Stage 10：VLM 风险判断

VLM 风险判断现在是可插拔 client：

- `mock`：默认模式，不调用真实 API，适合作为稳定 baseline
- `api`：OpenAI-compatible HTTP API 模式，从环境变量读取 API key
- `local`：本地大模型占位，尚未实现

mock 模式：

```bash
python scripts/run_vlm_risk.py \
  --predictions outputs/predictions/cv_predictions.csv \
  --history outputs/predictions/trajectories_bev_filtered.csv \
  --bev-image outputs/figures/bev_trajectories.png \
  --vlm-mode mock
```

输出：

- `reports/vlm_risk/risk_assessment.json`
- `reports/vlm_risk/vlm_prompt.txt`
- `reports/vlm_risk/vlm_raw_response.txt`
- `reports/vlm_risk/vlm_context_compact.json`
- `reports/vlm_risk/vlm_context_full_stats.json`

dry-run 只生成并打印 prompt，不调用 API：

```bash
python scripts/run_vlm_risk.py \
  --predictions outputs/predictions/cv_predictions.csv \
  --history outputs/predictions/trajectories_bev_filtered.csv \
  --bev-image outputs/figures/bev_trajectories.png \
  --vlm-mode api \
  --dry-run
```

API 模式需要先设置环境变量。当前实现使用完整 Chat Completions URL，所以请设置 `VLM_API_URL`，不要设置 `VLM_API_BASE_URL`。默认 key 名称来自 `configs/vlm.yaml` 的 `api_key_env`。

阿里云百炼 / DashScope Qwen-VL OpenAI-compatible 示例：

```bash
export VLM_API_KEY="<YOUR_BAILIAN_API_KEY>"
export VLM_API_URL="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
export VLM_MODEL="qwen3-vl-flash"
```

模型名优先级：

```text
CLI --vlm-model > 环境变量 VLM_MODEL > configs/vlm.yaml 默认 model
```

dry-run 查看 prompt，不调用 API：

```bash
python scripts/run_vlm_risk.py \
  --vlm-mode api \
  --vlm-model qwen3-vl-flash \
  --dry-run \
  --prompt-output reports/vlm_risk/vlm_prompt.txt \
  --context-output reports/vlm_risk/vlm_context_compact.json \
  --full-stats-output reports/vlm_risk/vlm_context_full_stats.json
```

VLM 输入会自动压缩为 embodied navigation risk summary，不会把完整 CSV 或上万行轨迹直接塞进 prompt。默认只保留最接近机器人路径的 5 个行人，每个行人最多采样 6 个预测点，并限制 prompt 长度：

```bash
python scripts/run_vlm_risk.py \
  --predictions outputs/predictions/cv_predictions.csv \
  --history outputs/predictions/trajectories_bev_filtered.csv \
  --frame-image outputs/runs/demo_mock_cv/current_frame.jpg \
  --bev-image outputs/runs/demo_mock_cv/bev_result.png \
  --vlm-mode api \
  --vlm-model qwen3-vl-flash \
  --top-k-pedestrians 5 \
  --max-points-per-track 6 \
  --max-prompt-chars 20000 \
  --dry-run \
  --prompt-output reports/vlm_risk/vlm_prompt.txt \
  --context-output reports/vlm_risk/vlm_context_compact.json \
  --full-stats-output reports/vlm_risk/vlm_context_full_stats.json
```

检查压缩前后统计与实际发送给 VLM 的 compact context：

```bash
python -m json.tool reports/vlm_risk/vlm_context_full_stats.json
python -m json.tool reports/vlm_risk/vlm_context_compact.json
```

真实 API 调用示例：

```bash
python scripts/run_vlm_risk.py \
  --predictions outputs/predictions/cv_predictions.csv \
  --history outputs/predictions/trajectories_bev_filtered.csv \
  --frame-image outputs/runs/demo_mock_cv/current_frame.jpg \
  --bev-image outputs/runs/demo_mock_cv/bev_result.png \
  --vlm-mode api \
  --vlm-model qwen3-vl-flash \
  --top-k-pedestrians 5 \
  --max-points-per-track 6 \
  --max-prompt-chars 20000
```

如果需要排查 400 Bad Request，先运行最小请求脚本：

```bash
python scripts/test_vlm_api_minimal.py --text-only --model qwen3-vl-flash
python scripts/test_vlm_api_minimal.py \
  --image outputs/runs/demo_mock_cv/current_frame.jpg \
  --model qwen3-vl-flash
python scripts/test_vlm_api_minimal.py \
  --image outputs/runs/demo_mock_cv/current_frame.jpg \
  --image outputs/runs/demo_mock_cv/bev_result.png \
  --model qwen3-vl-flash
```

保存脱敏请求摘要，不保存完整 base64，也不保存 API key：

```bash
python scripts/run_vlm_risk.py \
  --predictions outputs/predictions/cv_predictions.csv \
  --history outputs/predictions/trajectories_bev_filtered.csv \
  --frame-image outputs/runs/demo_mock_cv/current_frame.jpg \
  --bev-image outputs/runs/demo_mock_cv/bev_result.png \
  --vlm-mode api \
  --vlm-model qwen3-vl-flash \
  --top-k-pedestrians 5 \
  --max-points-per-track 6 \
  --save-request-payload-debug reports/vlm_risk/vlm_request_debug.json
```

如果 API 返回 HTTP 400，错误状态码、reason 和 response body 会保存到：

```text
reports/vlm_risk/vlm_error_response.txt
```

不要把 API key 写进代码、配置文件、README、日志或输出文件。

检查仓库中是否误写入 key：

```bash
grep -R "VLM_API_KEY\|api_key\|sk-" . --exclude-dir=.git --exclude-dir=.venv
```

`risk_assessment.json` 应包含：

```json
{
  "risk_level": "low|medium|high",
  "suggested_action": "move_forward|slow_down|stop|replan|choose_new_goal",
  "reason": "...",
  "critical_pedestrian_ids": [],
  "confidence": 0.0
}
```

验证输出：

```bash
python -m json.tool reports/vlm_risk/risk_assessment.json
```

不要报告 VLM 准确率，除非已经建立真实评估协议并运行实验。

## Stage 8：动态 Costmap 与 A* 规划

```bash
python scripts/run_planning.py \
  --predictions outputs/predictions/cv_predictions.csv \
  --risk-json reports/vlm_risk/risk_assessment.json \
  --hard-obstacle \
  --safety-radius 0.8 \
  --auto-adjust-goal \
  --max-goal-search-radius 20
```

输出：

- `outputs/figures/planning_result.png`
- `outputs/predictions/planned_path.csv`
- `outputs/logs/planning_metrics.json`

规划指标语义：

- `path_found`：A* 是否找到几何路径
- `collision_flag`：路径是否与障碍或行人风险区冲突
- `safe_path_flag`：`path_found and not collision_flag`
- `success_flag`：等于 `safe_path_flag`
- `goal_adjusted`：目标点被行人膨胀障碍占用时，是否启用 nearby safe goal
- `goal_adjustment_distance_grid`：grid cell 欧氏距离
- `goal_adjustment_distance_world`：BEV/world 坐标距离

## Stage 9：完整 Pipeline Demo

从单个输入视频生成完整 demo bundle：

```bash
python scripts/run_pipeline.py \
  --video data/samples/test.mp4 \
  --calibration configs/calibration.yaml \
  --predictor constant_velocity \
  --vlm-mode mock \
  --run-name demo_mock_cv
```

如果传入 `--run-name demo_mock_cv`，默认输出目录为：

```text
outputs/runs/demo_mock_cv/
```

也可以显式指定输出目录，`--output-dir` 会覆盖 `--run-name`：

```bash
python scripts/run_pipeline.py \
  --video data/samples/test.mp4 \
  --calibration configs/calibration.yaml \
  --predictor constant_velocity \
  --vlm-mode mock \
  --output-dir outputs/demo_run
```

Mac M4 CPU fallback：

```bash
python scripts/run_pipeline.py \
  --video data/samples/test.mp4 \
  --calibration configs/calibration.yaml \
  --predictor constant_velocity \
  --vlm-mode mock \
  --device cpu \
  --run-name demo_mock_cv_cpu
```

Qwen-VL API full pipeline 示例：

```bash
python scripts/run_pipeline.py \
  --video data/samples/test.mp4 \
  --predictor constant_velocity \
  --vlm-mode api \
  --vlm-model qwen3-vl-flash \
  --top-k-pedestrians 5 \
  --max-points-per-track 6 \
  --max-prompt-chars 20000 \
  --hard-obstacle \
  --safety-radius 0.8 \
  --auto-adjust-start \
  --max-start-search-radius 20 \
  --auto-adjust-goal \
  --max-goal-search-radius 40 \
  --run-name demo_qwen3_vl_flash
```

跳过 VLM 的 smoke test：

```bash
python scripts/run_pipeline.py \
  --video data/samples/test.mp4 \
  --calibration configs/calibration.yaml \
  --predictor constant_velocity \
  --skip-vlm \
  --run-name demo_skip_vlm
```

输出目录中会包含：

- `detection_result.mp4`
- `tracking_result.mp4`
- `bev_result.mp4`
- `bev_result.png`
- `prediction_result.png`
- `planning_result.png`
- `final_demo.mp4`
- `metrics.json`
- `risk_assessment.json`
- `vlm_prompt.txt`
- `vlm_context_compact.json`
- `vlm_context_full_stats.json`
- `vlm_pipeline_context.json`
- `vlm_request_debug.json`
- `vlm_error_response.txt`，仅 API 失败或调试时有实际错误内容
- `planning_result.png`
- `planned_path.csv`
- `pipeline_config.json`
- `video_audit.json`

`pipeline_config.json` 会记录输入视频、predictor、VLM 模式、`safety_radius`、hard obstacle 配置、auto-adjust-start/goal、运行时间戳和当前 git commit hash。`video_audit.json` 会记录输入视频、中间视频和最终 demo 的 FPS、帧数、时长、分辨率与可读性。

当 hard obstacle 模式下 start 或 goal 落入行人膨胀障碍，可以显式启用：

```bash
--auto-adjust-start --max-start-search-radius 20
--auto-adjust-goal --max-goal-search-radius 20
```

默认启用 `--prefer-connected-goal`，goal adjustment 会优先选择与 adjusted start 在同一 free-space connected component 中的 free cell。可选启用 `--prefer-largest-free-component`，在没有已知连通目标时优先选择最大 free component。

`metrics.json` 的 `planning_safety` 和 `planning_metrics` 会记录 `start_in_obstacle`、`goal_in_obstacle`、`start_adjusted`、`goal_adjusted`、`path_found`、`safe_path_flag`、`success_flag`、`adjusted_start_component_id`、`adjusted_goal_component_id`、`start_goal_same_component`、`num_free_components`、`largest_free_component_size`、`free_cell_ratio`、`obstacle_cell_ratio`、`num_inflated_obstacle_cells` 和 `expanded_nodes`。

如果 `planner_message=start_goal_disconnected`，说明 start 与 goal 不在同一 free-space component。此时可以尝试增大 `--max-goal-search-radius`，启用 `--prefer-largest-free-component`，或降低 `--safety-radius`。如果 `free_cell_ratio` 低于 5%，系统会 warning：costmap 几乎被阻塞，建议降低 `safety_radius` 或使用时间维度规划。

Full pipeline 中 VLM 会先生成风险判断供 planner 使用；planning 完成后，pipeline 会把 `planning_metrics.json` 合并进 `vlm_pipeline_context.json`，再刷新最终的 `vlm_context_compact.json`、`vlm_prompt.txt` 和 `risk_assessment.json`。因此最终 compact context 的 `planner` 字段应包含 `safety_radius`、`path_found`、`collision_flag`、`safe_path_flag`、`success_flag`、`goal_in_obstacle`、`min_distance_to_pedestrians`、`final_action`、`original_goal_grid` 和 `adjusted_goal_grid`。

final demo 时长规则：

- 默认 `--demo-mode full`
- `final_demo.mp4` 使用输入视频作为时间基准
- 默认使用输入视频 FPS
- 默认输出与输入视频相同 frame count
- 只有显式传 `--max-frames` 时才截断
- `--demo-mode summary` 会生成短的 `summary_demo.mp4`，不覆盖 `final_demo.mp4`

检查任意视频时长：

```bash
python scripts/inspect_video.py --video outputs/demo_run/final_demo.mp4
```

输出字段包括：

- `exists`
- `fps`
- `frame_count`
- `duration_seconds`
- `width`
- `height`
- `readable_first_frame`
- `readable_last_frame`

## Mock 模式说明

当前仓库默认以 mock VLM 模式为主，适合本地端到端演示：

- 不需要外部 API key
- 风险判断可复现
- 方便检查 detection、tracking、BEV、prediction、planning 的系统集成
- 不声称 VLM 准确率

如果 pipeline 使用 `--vlm-mode api` 且 API 失败，系统会记录 `vlm_fallback_reason` 并回退到 mock，避免静默失败。真实 VLM 结果不会覆盖 mock baseline，除非用户显式传入 `--vlm-mode api`。

## 测试

运行全部测试：

```bash
.venv/bin/python -m pytest
```

运行 ruff：

```bash
.venv/bin/python -m ruff check .
```

## Roadmap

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

## 实验报告原则

不要编造实验结果。任何 README、报告或简历中的指标都必须来自实际运行输出，例如：

- `outputs/logs/*.json`
- `outputs/predictions/*.csv`
- `outputs/demo_run/metrics.json`
- `reports/project_report.md`

如果只运行了 toy calibration 或 mock VLM，请明确标注这是 MVP demo，而不是物理机器人真实性能。
