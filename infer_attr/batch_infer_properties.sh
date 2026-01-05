#!/bin/bash
# 批处理脚本：对多个 Agibot 任务进行物体属性预测（任务级并行）

# ==================== 配置 ====================
AGIBOT_ROOT="/home/wenyuan/Genie-Envisioner/gesim_video_gen_examples"
OUTPUT_DIR="./object_properties_output"

# GPU 配置
GPU_IDS=(2 3)  # 可用的 GPU 列表
NUM_GPUS=${#GPU_IDS[@]}

# 指定要处理的任务列表
SPECIFIC_TASKS=(327 351 352 354 356 357 358)

# 摄像头和帧配置
CAMERA="head"
FRAME_IDX=0

# 创建输出和日志目录
mkdir -p ${OUTPUT_DIR}
mkdir -p logs

# ==================== 任务级并行推理 ====================
echo "========================================"
echo "Batch Inference - Task Level Parallelism"
echo "========================================"
echo "Tasks: ${SPECIFIC_TASKS[@]}"
echo "GPUs: ${GPU_IDS[@]}"
echo "Camera: ${CAMERA}, Frame: ${FRAME_IDX}"
echo "========================================"
echo ""

job_count=0

for task_id in "${SPECIFIC_TASKS[@]}"; do
    task_root="${AGIBOT_ROOT}/task${task_id}"

    if [ ! -d "${task_root}" ]; then
        echo "Warning: Task directory not found: ${task_root}, skipping..."
        continue
    fi

    # 分配 GPU
    gpu_id=${GPU_IDS[$((job_count % NUM_GPUS))]}

    echo "[GPU ${gpu_id}] Processing Task ${task_id}"

    # 后台运行整个任务的推理（模型只加载一次）
    (
        export CUDA_VISIBLE_DEVICES=${gpu_id}
        python infer_task_batch.py \
            --task_root "${task_root}" \
            --task_id ${task_id} \
            --output_dir "${OUTPUT_DIR}" \
            --camera ${CAMERA} \
            --frame_idx ${FRAME_IDX}
    ) > logs/infer_task_${task_id}.log 2>&1 &

    ((job_count++))

    # 控制并行数量不超过 GPU 数量
    if [ $((job_count % NUM_GPUS)) -eq 0 ]; then
        echo "Waiting for current batch to complete..."
        wait
    fi
done

# 等待所有后台任务完成
echo "Waiting for all tasks to complete..."
wait

echo "========================================"
echo "All tasks completed!"
echo "Results saved to: ${OUTPUT_DIR}"
echo "Logs saved to: logs/"
echo "========================================"
