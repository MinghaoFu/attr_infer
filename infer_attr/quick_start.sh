#!/bin/bash
# 快速开始示例：处理单个任务的物体属性预测

echo "=========================================="
echo "Qwen Agibot 物体属性预测 - 快速开始"
echo "=========================================="
echo ""

# ==================== 配置 ====================
# TODO: 修改为你的实际路径
AGIBOT_ROOT="/path/to/agibot-world/beta"
TASK_ID="351"  # 要处理的任务 ID
GPU_ID="1"     # 使用的 GPU

# ==================== 检查配置 ====================
if [ "$AGIBOT_ROOT" = "/path/to/agibot-world/beta" ]; then
    echo "❌ 错误: 请先修改 AGIBOT_ROOT 为实际路径"
    echo "   编辑此脚本，修改第 8 行的 AGIBOT_ROOT 变量"
    exit 1
fi

TASK_JSON="${AGIBOT_ROOT}/task_info/task_${TASK_ID}.json"
OBSERVATIONS_ROOT="${AGIBOT_ROOT}/observations"

if [ ! -f "$TASK_JSON" ]; then
    echo "❌ 错误: 任务文件不存在: $TASK_JSON"
    exit 1
fi

echo "✓ 配置检查通过"
echo "  - Agibot 根目录: $AGIBOT_ROOT"
echo "  - 任务 ID: $TASK_ID"
echo "  - GPU: $GPU_ID"
echo ""

# ==================== 步骤 1: 提取视频帧 ====================
echo "步骤 1/2: 提取视频帧..."
echo "----------------------------------------"

# 检查帧是否已存在
FIRST_EPISODE=$(ls -1 ${OBSERVATIONS_ROOT}/${TASK_ID}/ | head -1)
FRAME_DIR="${OBSERVATIONS_ROOT}/${TASK_ID}/${FIRST_EPISODE}/videos/head_frames"

if [ -d "$FRAME_DIR" ] && [ -f "$FRAME_DIR/0.png" ]; then
    echo "✓ 视频帧已存在，跳过提取"
else
    echo "提取第 0 帧（用于属性预测）..."
    python extract_frames_from_mp4.py \
        --observations_root ${OBSERVATIONS_ROOT} \
        --task_id ${TASK_ID} \
        --frame_indices 0 \
        --cameras head

    if [ $? -eq 0 ]; then
        echo "✓ 帧提取完成"
    else
        echo "❌ 帧提取失败"
        exit 1
    fi
fi

echo ""

# ==================== 步骤 2: 运行物体属性预测 ====================
echo "步骤 2/2: 运行物体属性预测..."
echo "----------------------------------------"

export CUDA_VISIBLE_DEVICES=${GPU_ID}

python infer_object_properties.py \
    --task_json ${TASK_JSON} \
    --observations_root ${OBSERVATIONS_ROOT} \
    --output_dir ./object_properties_output \
    --camera head \
    --frame_idx 0

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ 完成！"
    echo "=========================================="
    echo ""
    echo "结果保存到: ./object_properties_output/object_properties_task_${TASK_ID}.json"
    echo ""
    echo "查看结果:"
    echo "  cat ./object_properties_output/object_properties_task_${TASK_ID}.json | jq"
    echo ""
else
    echo ""
    echo "❌ 推理失败，请检查错误信息"
    exit 1
fi
