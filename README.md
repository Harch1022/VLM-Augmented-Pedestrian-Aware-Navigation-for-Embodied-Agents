# VLM-Augmented Pedestrian-Aware Navigation for Embodied Agents

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MPS%20%2F%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![VLM](https://img.shields.io/badge/VLM-Qwen3--VL%20%7C%20Mock-6C63FF)
![License](https://img.shields.io/badge/License-MIT-green.svg)

> **Overview**: An end-to-end, auditable video-to-planning safety navigation system bridging **perception, prediction, VLM risk reasoning, and motion planning**. Starting from a single video stream, the pipeline runs **YOLO pedestrian detection → Multi-Object Tracking → Homography BEV mapping → short-horizon trajectory prediction (CV / CNN / Transformer) → compact-context Qwen3-VL risk assessment → dynamic hard-obstacle costmap → start/goal safety projection & free-space connected-component diagnostics → A* path planning**, exporting synchronized demo videos and reproducible `metrics.json` audits.


面向具身智能动态导航场景的离线视频驱动安全规划原型系统。项目从单个视频输入开始，串联行人检测、多目标跟踪、BEV 映射、短期轨迹预测、VLM 风险评估、动态 costmap、start/goal 安全调整、free-space connected component analysis 和 A* 路径规划，最终生成可审计的 demo 视频与 JSON/CSV 指标。

## 项目亮点

- 完整 video-to-planning pipeline：从输入视频到 `final_demo.mp4` 和 `metrics.json`。
- 支持真实 Qwen3-VL / 阿里云百炼 DashScope OpenAI-compatible API，同时保留稳定 `mock` 模式。
- 使用 compact VLM context，只向 VLM 传递结构化风险摘要，不把完整 CSV 直接塞进 prompt。
- 动态 hard-obstacle costmap：将预测行人轨迹膨胀为不可通行风险区域。
- 支持 start / goal 自动安全调整。
- 支持 free-space connected component analysis，诊断 `start_goal_disconnected`、`no_connected_goal_nearby` 等失败原因。
- `final_demo.mp4` 以输入视频为时间基准，记录 FPS、帧数、时长和可读性审计。
- `metrics.json` 记录 pipeline 配置、VLM 模式、planner 安全状态、视频审计和各阶段输出，便于复现实验。

## Demo 视频

https://github.com/user-attachments/assets/71920258-e432-47f8-98c2-d660fb871627


## 系统流程

```text
Input Video
  -> YOLO Pedestrian Detection
  -> SimpleIoUTracker Multi-Object Tracking
  -> Homography / BEV Mapping
  -> Trajectory Prediction
  -> Compact VLM Context
  -> Qwen3-VL or Mock Risk Assessment
  -> Dynamic Costmap
  -> Start/Goal Safety Adjustment
  -> Connected Component Check
  -> A* Planning
  -> Final Demo Video + Metrics
```

## 项目结构

当前仓库主要结构如下：

```text
configs/
  calibration.yaml      # BEV homography toy calibration
  detector.yaml
  planner.yaml
  predictor.yaml
  tracker.yaml
  vlm.yaml              # VLM provider/model/API endpoint defaults
data/
  raw/
  processed/
  samples/              # 本地样例视频目录；大文件默认不提交
outputs/
  figures/
  logs/
  predictions/
  runs/                 # pipeline run 输出目录；默认被 .gitignore 忽略
  videos/
reports/
  final_metrics_qwen3_vl_replan_success.json
  final_risk_assessment_qwen3_vl_replan_success.json
  project_report.md
scripts/
  run_detection.py
  run_tracking.py
  run_bev_mapping.py
  evaluate_predictor.py
  train_predictor.py
  run_vlm_risk.py
  run_planning.py
  run_pipeline.py
  inspect_video.py
  test_vlm_api_minimal.py
src/
  calibration/
  detection/
  tracking/
  prediction/
  vlm/
  planning/
  visualization/
tests/
```

说明：`outputs/`、`.env`、`.venv`、checkpoint、视频等大文件或敏感文件默认不提交。仓库中当前没有 `LICENSE` 文件。

## 环境要求

开发目标环境：

- macOS Apple Silicon，已在 MacBook M4 开发环境中使用
- Python 3.11
- 不使用 CUDA
- PyTorch 设备选择遵循：

```python
device = "mps" if torch.backends.mps.is_available() else "cpu"
```

核心依赖见 `requirements.txt`：

- PyTorch / torchvision / torchaudio
- Ultralytics YOLO
- OpenCV
- NumPy / pandas / matplotlib / SciPy / scikit-learn
- PyYAML / tqdm / rich
- pytest / ruff

推荐安装方式：

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .
```

如果不使用 `uv`：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

MPS 兼容性有问题时，可在支持 `--device` 的脚本中使用 `--device cpu`。

## Qwen3-VL / 百炼 API 配置

当前 API client 从环境变量读取 key。

阿里云百炼 / DashScope OpenAI-compatible 配置示例：

```bash
export VLM_API_KEY="<YOUR_BAILIAN_API_KEY>"
export VLM_API_URL="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
export VLM_MODEL="qwen3-vl-flash"
```

安全检查环境变量，不打印真实 key：

```bash
python - <<'PY'
import os
print("VLM_API_KEY exists:", bool(os.getenv("VLM_API_KEY")))
print("VLM_API_KEY length:", len(os.getenv("VLM_API_KEY") or ""))
print("VLM_API_URL:", os.getenv("VLM_API_URL"))
print("VLM_MODEL:", os.getenv("VLM_MODEL"))
PY
```

模型名优先级：

```text
CLI --vlm-model > 环境变量 VLM_MODEL > configs/vlm.yaml 默认 model
```

当前实现使用完整 Chat Completions URL，即 `VLM_API_URL`，不是 `VLM_API_BASE_URL`。

## 最小 VLM API 测试

`scripts/test_vlm_api_minimal.py` 可用于隔离检查 key、endpoint、模型和图片 base64 payload。

文本请求：

```bash
python scripts/test_vlm_api_minimal.py --text-only --model qwen3-vl-flash
```

单图请求：

```bash
python scripts/test_vlm_api_minimal.py \
  --image outputs/runs/demo_mock_cv/current_frame.jpg \
  --model qwen3-vl-flash
```

双图请求：

```bash
python scripts/test_vlm_api_minimal.py \
  --image outputs/runs/demo_mock_cv/current_frame.jpg \
  --image outputs/runs/demo_mock_cv/bev_result.png \
  --model qwen3-vl-flash
```

如果上述图片不存在，先运行一次 mock pipeline 生成 `outputs/runs/demo_mock_cv/`。

## 运行 Pipeline

### Mock 调试模式

不需要 API key，适合检查 detection / tracking / BEV / prediction / planning / final demo 的本地闭环。

```bash
python scripts/run_pipeline.py \
  --video data/samples/example.mp4 \
  --predictor constant_velocity \
  --vlm-mode mock \
  --hard-obstacle \
  --safety-radius 0.5 \
  --auto-adjust-start \
  --max-start-search-radius 80 \
  --auto-adjust-goal \
  --max-goal-search-radius 120 \
  --prefer-connected-goal \
  --prefer-largest-free-component \
  --run-name demo_mock_cv
```

### Qwen3-VL API 模式

以下命令为当前已验证的真实 API full pipeline 命令。运行前需设置 `VLM_API_KEY`、`VLM_API_URL` 和 `VLM_MODEL`。

```bash
python scripts/run_pipeline.py \
  --video data/samples/example.mp4 \
  --predictor constant_velocity \
  --vlm-mode api \
  --vlm-model "$VLM_MODEL" \
  --top-k-pedestrians 5 \
  --max-points-per-track 6 \
  --max-prompt-chars 20000 \
  --hard-obstacle \
  --safety-radius 0.5 \
  --auto-adjust-start \
  --max-start-search-radius 80 \
  --auto-adjust-goal \
  --max-goal-search-radius 120 \
  --prefer-connected-goal \
  --prefer-largest-free-component \
  --run-name demo_qwen3_vl_flash_replan_success
```

输出目录：

```text
outputs/runs/demo_qwen3_vl_flash_replan_success/
```

检查 metrics：

```bash
python -m json.tool outputs/runs/demo_qwen3_vl_flash_replan_success/metrics.json
```

检查 VLM mode 和 planner 安全摘要：

```bash
python - <<'PY'
import json
path = "outputs/runs/demo_qwen3_vl_flash_replan_success/metrics.json"
metrics = json.load(open(path))
print("vlm_mode_used:", metrics["vlm"]["vlm_mode_used"])
print(json.dumps(metrics["planning_safety"], indent=2))
PY
```

检查 demo 视频：

```bash
python scripts/inspect_video.py \
  --video outputs/runs/demo_qwen3_vl_flash_replan_success/final_demo.mp4
```

## 已验证结果

以下结果来自当前仓库中实际存在的：

- `outputs/runs/demo_qwen3_vl_flash_replan_success/metrics.json`
- `outputs/runs/demo_qwen3_vl_flash_replan_success/risk_assessment.json`
- `outputs/runs/demo_qwen3_vl_flash_replan_success/vlm_context_compact.json`
- `outputs/runs/demo_qwen3_vl_flash_replan_success/final_demo.mp4`
- 可提交摘要：`reports/final_metrics_qwen3_vl_replan_success.json`
- 可提交摘要：`reports/final_risk_assessment_qwen3_vl_replan_success.json`

验证 run：

```text
run_name = demo_qwen3_vl_flash_replan_success
vlm_mode_used = api
predictor = constant_velocity
safety_radius = 0.5
```

视频审计结果：

```json
{
  "fps": 25.0,
  "frame_count": 1292,
  "duration_seconds": 51.68,
  "width": 1278,
  "height": 720,
  "readable_first_frame": true,
  "readable_last_frame": true
}
```

pipeline 记录的 demo 写帧结果：

```json
{
  "written_frames": 1292,
  "expected_frames": 1292,
  "fps_used": 25.0,
  "demo_mode": "full"
}
```

Qwen3-VL 风险判断输出摘要：

```json
{
  "risk_level": "high",
  "suggested_action": "stop",
  "critical_pedestrian_ids": [85, 28, 96, 23, 82],
  "confidence": 0.95,
  "vlm_mode_used": "api",
  "vlm_fallback_reason": null
}
```

注意：这里的 `confidence` 是 VLM 返回字段，不代表经过标注数据集验证的准确率。

planning safety 关键结果：

```json
{
  "start_in_obstacle": true,
  "goal_in_obstacle": true,
  "start_adjusted": true,
  "goal_adjusted": true,
  "path_found": true,
  "safe_path_flag": true,
  "success_flag": true,
  "planner_message": "success",
  "original_start_grid": {
    "row": 5,
    "col": 60
  },
  "adjusted_start_grid": {
    "row": 0,
    "col": 65
  },
  "original_goal_grid": {
    "row": 55,
    "col": 60
  },
  "adjusted_goal_grid": {
    "row": 47,
    "col": 71
  },
  "adjusted_start_component_id": 3,
  "adjusted_goal_component_id": 3,
  "start_goal_same_component": true,
  "num_free_components": 29,
  "largest_free_component_size": 10092,
  "free_cell_ratio": 0.3723214285714286,
  "obstacle_cell_ratio": 0.6276785714285714,
  "num_inflated_obstacle_cells": 21090,
  "expanded_nodes": 121
}
```

该 run 中，原始 start 和 goal 都位于动态 hard-obstacle 区域内。系统启用 start/goal 自动调整后，将 adjusted start 和 adjusted goal 放到同一个 free-space connected component 中，随后 A* 找到安全路径：

```json
{
  "path_length": 10.014213562373092,
  "min_distance_to_pedestrians": 0.510180315733566,
  "num_collision_cells": 0,
  "collision_flag": false,
  "safe_path_flag": true,
  "final_action": "replan"
}
```

## 主要输出文件

一次 pipeline run 会在 `outputs/runs/<run_name>/` 下生成多种可审计文件。当前成功 run 中存在：

- `final_demo.mp4`
- `metrics.json`
- `risk_assessment.json`
- `risk_decisions.json`
- `vlm_context_compact.json`
- `vlm_context_full_stats.json`
- `vlm_pipeline_context.json`
- `vlm_prompt.txt`
- `vlm_raw_response.txt`
- `vlm_request_debug.json`
- `planning_result.png`
- `planning_metrics.json`
- `planned_path.csv`
- `prediction_result.png`
- `predictor_metrics.json`
- `bev_result.png`
- `bev_result.mp4`
- `bev_audit.json`
- `detection_result.mp4`
- `tracking_result.mp4`
- `detections.csv`
- `trajectories.csv`
- `trajectories.json`
- `trajectories_bev.csv`
- `predictions.csv`
- `pipeline_config.json`
- `video_audit.json`

`vlm_request_debug.json` 是脱敏请求摘要，不保存完整 base64，也不保存 API key。

## 单模块命令

检测：

```bash
python scripts/run_detection.py \
  --video data/samples/example.mp4 \
  --output-video outputs/videos/detection_result.mp4 \
  --output-csv outputs/predictions/detections.csv \
  --model yolov8n.pt \
  --device auto
```

跟踪：

```bash
python scripts/run_tracking.py \
  --detections outputs/predictions/detections.csv \
  --video data/samples/example.mp4
```

BEV 映射：

```bash
python scripts/run_bev_mapping.py \
  --trajectories outputs/predictions/trajectories.csv \
  --config configs/calibration.yaml
```

轨迹预测 baseline：

```bash
python scripts/evaluate_predictor.py \
  --input outputs/predictions/trajectories_bev.csv \
  --method constant_velocity
```

VLM 风险判断 dry-run：

```bash
python scripts/run_vlm_risk.py \
  --predictions outputs/predictions/cv_predictions.csv \
  --history outputs/predictions/trajectories_bev.csv \
  --bev-image outputs/figures/bev_trajectories.png \
  --vlm-mode api \
  --vlm-model qwen3-vl-flash \
  --dry-run
```

规划：

```bash
python scripts/run_planning.py \
  --predictions outputs/predictions/cv_predictions.csv \
  --risk-json reports/vlm_risk/risk_assessment.json \
  --hard-obstacle \
  --safety-radius 0.5 \
  --auto-adjust-start \
  --max-start-search-radius 80 \
  --auto-adjust-goal \
  --max-goal-search-radius 120 \
  --prefer-connected-goal \
  --prefer-largest-free-component
```

视频审计：

```bash
python scripts/inspect_video.py --video outputs/runs/demo_qwen3_vl_flash_replan_success/final_demo.mp4
```

## 安全与调试

### API key 防泄露

不要提交 `.env`、`*.env`、真实 API key、token 或账号信息。提交前可运行：

```bash
grep -R "sk-\|VLM_API_KEY\|api_key" . \
  --exclude-dir=.git \
  --exclude-dir=.venv
```

变量名、占位符和测试中的 placeholder 可以出现；真实 key 不应出现。

### API 400 / payload 调试

如果 API 返回 HTTP 400 或 payload 错误，优先检查：

- `outputs/runs/<run_name>/vlm_error_response.txt`
- `outputs/runs/<run_name>/vlm_request_debug.json`
- `outputs/runs/<run_name>/vlm_context_full_stats.json`
- `outputs/runs/<run_name>/vlm_context_compact.json`

`vlm_request_debug.json` 只记录模型名、prompt 长度、图片 MIME、文件大小、data URL 长度等摘要。

### Planner 状态解释

常见 `planner_message`：

- `success`：A* 找到几何路径，且 collision checker 判定安全。
- `start_in_obstacle`：原始 start 落在障碍区域，且未成功调整。
- `goal_in_obstacle`：原始 goal 落在障碍区域，且未成功调整。
- `no_free_start_nearby`：搜索半径内找不到可用 start。
- `no_free_goal_nearby`：搜索半径内找不到可用 goal。
- `no_connected_goal_nearby`：附近有 free goal，但不在 start 所在 connected component 内。
- `start_goal_disconnected`：start 与 goal 位于不同 free-space component。
- `collision_on_path`：A* 找到路径，但安全检查发现碰撞或过近。
- `no_path`：没有可达路径。

如果仍然没有安全路径，可以依次尝试：

1. 增大 `--max-goal-search-radius`
2. 增大 `--max-start-search-radius`
3. 启用 `--prefer-largest-free-component`
4. 降低 `--safety-radius`
5. 如果 `free_cell_ratio < 0.05`，说明 costmap 几乎被 hard obstacle 塞满，应考虑降低安全半径或引入 temporal planning

## 测试与代码质量

运行测试：

```bash
.venv/bin/python -m pytest
```

运行 ruff：

```bash
.venv/bin/python -m ruff check .
```

当前开发版本已验证：

```text
71 passed
ruff: All checks passed
```


## 后续工作

- 使用真实场景标定点替换 toy calibration。
- 引入 temporal planning，区分不同时间步的行人风险。
- 将 CNN / Transformer predictor 接入最终 demo 并进行公平对比。
- 接入 ROS2 或仿真器，加入机器人动力学与控制约束。
- 构建多场景 benchmark，记录成功率、碰撞率、运行时间等可复现实验指标。
- 对比 mock、Qwen3-VL、其他 VLM 或本地 VLM 的风险解释差异。
- 制作 demo GIF、dashboard 或交互式结果浏览页面。

## License

本项目暂未指定开源许可证。

## 致谢

本项目使用或兼容以下开源 / 平台能力：

- PyTorch
- OpenCV
- Ultralytics YOLO
- NumPy / pandas / matplotlib / SciPy / scikit-learn
- Qwen3-VL / 阿里云百炼 DashScope OpenAI-compatible API

