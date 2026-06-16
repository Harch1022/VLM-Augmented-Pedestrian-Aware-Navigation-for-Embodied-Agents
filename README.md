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

## Stage 7：VLM 风险判断

默认 mock 模式，不调用真实 API：

```bash
python scripts/run_vlm_risk.py \
  --predictions outputs/predictions/cv_predictions.csv \
  --history outputs/predictions/trajectories_bev_filtered.csv \
  --bev-image outputs/figures/bev_trajectories.png \
  --mode mock
```

输出：

- `reports/vlm_risk/risk_assessment.json`
- `reports/vlm_risk/risk_prompt.txt`

mock client 根据预测行人与机器人路径的几何距离给出：

```json
{
  "risk_level": "low|medium|high",
  "reason": "...",
  "suggested_action": "move_forward|slow_down|stop|turn_left|turn_right",
  "critical_pedestrian_ids": []
}
```

真实 VLM client 目前是接口占位，不硬编码 API key。没有 API key 时会自动回退到 mock。不要报告 VLM 准确率，除非已经建立真实评估协议并运行实验。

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
  --output-dir outputs/demo_run_cpu
```

跳过 VLM 的 smoke test：

```bash
python scripts/run_pipeline.py \
  --video data/samples/test.mp4 \
  --calibration configs/calibration.yaml \
  --predictor constant_velocity \
  --skip-vlm \
  --output-dir outputs/demo_run_skip_vlm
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
- `risk_decisions.json`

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

真实 VLM API 接入应作为后续扩展，并且必须补充隐私、安全、成本和评估协议。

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
