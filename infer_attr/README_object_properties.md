# Qwen Agibot 物体属性预测

基于 Qwen3-VL-8B-Instruct 模型对 Agibot 数据集中的物体进行属性预测。

## 功能概述

从 Agibot 数据集的任务指令中：
1. **自动提取目标物体**（从 action_text 中解析）
2. **视觉-语言推理**（基于 Qwen3-VL）
3. **预测 10 个物体属性**（质量、材料、密度等）
4. **输出结构化 JSON 结果**

## 预测的物体属性

| 属性 | 说明 | 示例值 |
|------|------|--------|
| `mass` | 质量类别 | light, medium, heavy |
| `fragility` | 脆弱性 | fragile, somewhat_fragile, robust |
| `deformability` | 可变形性 | rigid, semi_deformable, deformable, soft |
| `density` | 密度 | low, medium, high |
| `liquid_capacity` | 液体容量 | none, small, medium, large |
| `material` | 材料 | plastic, metal, glass, wood, fabric, ceramic |
| `transparency` | 透明度 | transparent, translucent, opaque |
| `contents` | 内容物 | empty, liquid, solid, food, unknown |
| `can_contain_liquid` | 能否容纳液体 | yes, no |
| `is_sealed` | 是否密封 | yes, no, not_applicable |

## 数据集结构

```
agibot-world/beta/
├── task_info/
│   ├── task_351.json          # 任务指令 JSON
│   ├── task_352.json
│   └── ...
├── observations/
│   ├── 351/                   # Task ID
│   │   ├── 1/                 # Episode ID
│   │   │   └── videos/
│   │   │       ├── head_color.mp4
│   │   │       ├── hand_left_color.mp4
│   │   │       └── hand_right_color.mp4
│   │   ├── 2/
│   │   └── ...
│   └── ...
└── parameters/
    └── ...
```

### task_351.json 示例

```json
[
  {
    "episode_id": 1,
    "task_name": "Pickup items in the supermarket",
    "label_info": {
      "action_config": [
        {"action_text": "Retrieve cucumber from shelf."},
        {"action_text": "Place held cucumber into plastic bag in shopping cart."},
        {"action_text": "Retrieve tomato from shelf."},
        {"action_text": "Place held tomato into plastic bag in shopping cart."}
      ]
    }
  }
]
```

## 使用方法

### 方法 1: 单个任务推理

#### 步骤 1: 提取视频帧（如果还没有）

```bash
python extract_frames_from_mp4.py \
  --observations_root /path/to/agibot-world/beta/observations \
  --task_id 351 \
  --frame_indices 0  # 只提取第 0 帧
```

#### 步骤 2: 运行物体属性预测

```bash
python infer_object_properties.py \
  --task_json /path/to/agibot-world/beta/task_info/task_351.json \
  --observations_root /path/to/agibot-world/beta/observations \
  --output_dir ./object_properties_output \
  --camera head \
  --frame_idx 0
```

**参数说明:**
- `--task_json`: 任务 JSON 文件路径
- `--observations_root`: observations 根目录
- `--output_dir`: 输出目录（默认: `./object_properties_output`）
- `--camera`: 使用的摄像头（默认: `head`）
- `--frame_idx`: 使用的帧索引（默认: `0`）
- `--checkpoint_path`: 模型路径（默认: `Qwen/Qwen3-VL-8B-Instruct`）
- `--gpu_id`: 指定 GPU ID

### 方法 2: 批处理多个任务

修改 `batch_infer_properties.sh` 中的配置：

```bash
# 编辑脚本
vim batch_infer_properties.sh

# 修改以下配置
AGIBOT_ROOT="/path/to/agibot-world/beta"
GPU_IDS=(0 1)  # 可用的 GPU
SPECIFIC_TASKS=(351 352 353)  # 要处理的任务，留空则处理所有
```

运行批处理：

```bash
bash batch_infer_properties.sh
```

脚本会：
- ✅ 自动扫描任务
- ✅ 跳过已完成的任务
- ✅ 多 GPU 并行处理
- ✅ 保存日志到 `logs/` 目录

## 输出格式

### 输出文件: `object_properties_task_351.json`

```json
[
  {
    "task_id": "351",
    "episode_id": "1",
    "task_name": "Pickup items in the supermarket",
    "objects": [
      {
        "object": "cucumber",
        "properties": {
          "mass": "light",
          "fragility": "somewhat_fragile",
          "deformability": "semi_deformable",
          "density": "low",
          "liquid_capacity": "none",
          "material": "organic",
          "transparency": "opaque",
          "contents": "solid",
          "can_contain_liquid": "no",
          "is_sealed": "not_applicable"
        }
      },
      {
        "object": "tomato",
        "properties": {
          "mass": "light",
          "fragility": "fragile",
          "deformability": "soft",
          "density": "medium",
          "liquid_capacity": "none",
          "material": "organic",
          "transparency": "translucent",
          "contents": "liquid",
          "can_contain_liquid": "no",
          "is_sealed": "no"
        }
      }
    ]
  }
]
```

## 工作流程

```
┌─────────────────────────────────────────────────────────────┐
│                  物体属性预测工作流程                          │
└─────────────────────────────────────────────────────────────┘

1. 读取任务 JSON
   ↓
   - task_351.json
   - Episode 1, 2, 3, ...

2. 提取目标物体
   ↓
   - "Retrieve cucumber from shelf." → 提取 "cucumber"
   - "Place held tomato..." → 提取 "tomato"

3. 加载图像
   ↓
   - observations/351/1/videos/head_frames/0.png
   - 或从 MP4 直接读取

4. 构建 Prompt
   ↓
   - 任务上下文: "Pickup items in the supermarket"
   - 目标物体: "cucumber"
   - 要求: 预测 10 个属性的 JSON 输出

5. Qwen3-VL 推理
   ↓
   - 多模态理解（图像 + 文本）
   - 生成结构化 JSON

6. 保存结果
   ↓
   - object_properties_task_351.json
```

## 物体提取规则

脚本使用正则表达式从 action_text 中提取物体：

```python
# 识别的动作动词
action_verbs = [
    'retrieve', 'place', 'pick', 'put', 'grasp', 'hold',
    'move', 'transfer', 'grab', 'take', 'insert', 'remove'
]

# 匹配模式
"Retrieve cucumber from shelf." → "cucumber"
"Place held tomato into bag." → "tomato"
"Grasp the apple." → "apple"
```

## GPU 配置

### 修改默认 GPU

在 `infer_object_properties.py` 中：

```python
GPU_ID = "1"  # 修改为你的 GPU ID
```

### 命令行指定 GPU

```bash
CUDA_VISIBLE_DEVICES=0 python infer_object_properties.py ...
```

或使用参数：

```bash
python infer_object_properties.py --gpu_id 0 ...
```

## 常见问题

### Q1: 图像文件不存在？

**原因**: MP4 视频还没有提取帧

**解决**: 运行帧提取脚本

```bash
python extract_frames_from_mp4.py \
  --observations_root /path/to/observations \
  --task_id 351
```

### Q2: 内存不足（OOM）？

**解决**: 调整 `gpu_memory_utilization`

在 `infer_object_properties.py` 中修改：

```python
llm = LLM(
    gpu_memory_utilization=0.4,  # 从 0.5 降到 0.4
    max_model_len=4096,           # 从 8192 降到 4096
    ...
)
```

### Q3: JSON 解析失败？

**原因**: 模型输出格式不符合预期

**解决**: 检查日志中的 `raw_output`，可能需要调整 prompt 或使用更严格的输出格式约束

### Q4: 物体提取不准确？

**解决**: 在 `extract_objects_from_action()` 中添加更多规则或使用 NLP 库（如 spaCy）

## 性能优化建议

1. **批处理**: 使用 `batch_infer_properties.sh` 进行多 GPU 并行
2. **只提取需要的帧**: 使用 `--frame_indices 0` 只提取第一帧
3. **降低显存占用**: 调整 `gpu_memory_utilization` 和 `max_model_len`
4. **缓存模型**: 多次推理时，模型只加载一次

## 文件说明

| 文件 | 说明 |
|------|------|
| `infer_object_properties.py` | 核心推理脚本 |
| `batch_infer_properties.sh` | 批处理脚本 |
| `extract_frames_from_mp4.py` | MP4 帧提取工具 |
| `infer.py` | 原始 Qwen 推理脚本（参考） |
| `README_object_properties.md` | 本文档 |

## 依赖安装

```bash
conda activate qwen  # 激活环境

pip install opencv-python  # 用于帧提取
pip install tqdm           # 进度条显示
```

## 下一步扩展

- [ ] 支持视频输入（而不是单帧）
- [ ] 添加物体检测模型（更准确的物体定位）
- [ ] 支持多物体关系推理
- [ ] 集成到机器人决策系统
- [ ] 添加属性预测的置信度评分

## 参考

- **Qwen3-VL**: https://github.com/QwenLM/Qwen2-VL
- **Agibot 数据集**: Genie-Envisioner 项目
- **vLLM**: https://github.com/vllm-project/vllm
