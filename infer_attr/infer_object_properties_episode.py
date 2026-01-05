# -*- coding: utf-8 -*-
"""
物体属性预测推理脚本（Episode 级别）
针对单个 episode 目录进行推理
"""
import torch
import json
import os
import re
from pathlib import Path
from typing import List, Dict
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

# ==================== GPU 配置 ====================
GPU_ID = "1"  # 修改这里来选择不同的 GPU
os.environ['CUDA_VISIBLE_DEVICES'] = GPU_ID
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

# ==================== 物体属性定义 ====================
OBJECT_PROPERTIES = [
    "mass",
    "fragility",
    "deformability",
    "density",
    "liquid_capacity",
    "material",
    "transparency",
    "contents",
    "can_contain_liquid",
    "is_sealed",
]


def extract_objects_from_task_name(task_name: str) -> List[str]:
    """
    从任务名称中提取物体
    例如: "Pickup items in the supermarket" -> 尝试从更详细的描述中提取
    """
    # 常见物体词汇
    common_objects = [
        'apple', 'banana', 'orange', 'cucumber', 'tomato', 'carrot', 'corn',
        'bottle', 'can', 'cup', 'bowl', 'plate', 'glass',
        'bag', 'box', 'container',
        'phone', 'book', 'pen', 'paper'
    ]

    found_objects = []
    task_lower = task_name.lower()

    for obj in common_objects:
        if obj in task_lower:
            found_objects.append(obj)

    return found_objects if found_objects else ['object']  # 如果没找到，返回通用'object'


def create_object_property_prompt(object_name: str, task_context: str) -> str:
    """创建物体属性预测的 prompt"""
    prompt = f"""You are analyzing objects in a robotic manipulation task.

Task Context: {task_context}

Object to analyze: {object_name}

Please predict the following properties of this object based on the image. Provide your answer in JSON format.

Properties to predict:
1. mass: Estimate the mass category (light/medium/heavy)
2. fragility: How fragile is the object? (fragile/somewhat_fragile/robust)
3. deformability: Can it deform? (rigid/semi_deformable/deformable/soft)
4. density: Estimate density (low/medium/high)
5. liquid_capacity: Can it hold liquid? If yes, how much? (none/small/medium/large)
6. material: What is it made of? (plastic/metal/glass/wood/fabric/ceramic/paper/other)
7. transparency: How transparent is it? (transparent/translucent/opaque)
8. contents: What's inside? (empty/liquid/solid/food/unknown)
9. can_contain_liquid: Can it contain liquid? (yes/no)
10. is_sealed: Is it sealed/closed? (yes/no/not_applicable)

Respond ONLY with a valid JSON object in this exact format:
{{
    "object": "{object_name}",
    "properties": {{
        "mass": "...",
        "fragility": "...",
        "deformability": "...",
        "density": "...",
        "liquid_capacity": "...",
        "material": "...",
        "transparency": "...",
        "contents": "...",
        "can_contain_liquid": "...",
        "is_sealed": "..."
    }}
}}"""
    return prompt


def prepare_inputs_for_vllm(messages, processor):
    """准备 vLLM 输入"""
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages,
        image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True,
        return_video_metadata=True
    )

    mm_data = {}
    if image_inputs is not None:
        mm_data['image'] = image_inputs
    if video_inputs is not None:
        mm_data['video'] = video_inputs

    return {
        'prompt': text,
        'multi_modal_data': mm_data,
        'mm_processor_kwargs': video_kwargs
    }


def infer_episode(
    episode_dir: str,
    output_file: str,
    task_id: str,
    episode_id: str,
    checkpoint_path: str = "Qwen/Qwen3-VL-8B-Instruct",
    camera: str = "head",
    frame_idx: int = 0
):
    """
    对单个 episode 进行物体属性预测

    Args:
        episode_dir: episode 目录路径
        output_file: 输出 JSON 文件路径
        task_id: 任务 ID
        episode_id: episode ID
        checkpoint_path: 模型路径
        camera: 摄像头名称
        frame_idx: 帧索引
    """
    print(f"\n{'='*60}")
    print(f"Processing Task {task_id}, Episode {episode_id}")
    print(f"Episode Dir: {episode_dir}")

    # 检查图像是否存在
    image_path = Path(episode_dir) / f"{camera}_color" / f"{frame_idx}.png"
    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        return

    print(f"Image: {image_path}")

    # 假设任务名称（实际应该从某个配置文件读取）
    # 这里简化处理，可以根据实际情况修改
    task_name = f"Task {task_id}"  # TODO: 从实际的任务配置中读取

    # 提取或假设目标物体
    # 由于没有 task JSON，这里使用一个通用的物体列表
    # 实际使用时可能需要手动指定或从其他来源获取
    target_objects = extract_objects_from_task_name(task_name)

    if not target_objects:
        target_objects = ['object']  # 默认分析场景中的物体

    print(f"Target Objects: {target_objects}")

    # 初始化模型（只在第一次调用时初始化）
    if not hasattr(infer_episode, 'llm'):
        print(f"Initializing model: {checkpoint_path}")
        infer_episode.processor = AutoProcessor.from_pretrained(checkpoint_path)
        infer_episode.llm = LLM(
            model=checkpoint_path,
            mm_encoder_tp_mode="data",
            tensor_parallel_size=1,
            gpu_memory_utilization=0.35,  # 降低到 0.35 以支持并行
            max_model_len=4096,            # 降低序列长度以节省显存
            seed=0
        )
        infer_episode.sampling_params = SamplingParams(
            temperature=0,
            max_tokens=512,
            top_k=-1,
            stop_token_ids=[],
        )

    processor = infer_episode.processor
    llm = infer_episode.llm
    sampling_params = infer_episode.sampling_params

    # 为每个物体推理
    episode_results = {
        'task_id': task_id,
        'episode_id': episode_id,
        'episode_dir': str(episode_dir),
        'image_path': str(image_path),
        'task_name': task_name,
        'objects': []
    }

    for obj_name in target_objects:
        print(f"  Analyzing object: {obj_name}")

        # 构建 prompt
        prompt = create_object_property_prompt(obj_name, task_name)

        # 构建 messages
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": prompt}
            ]
        }]

        # 准备输入
        inputs = prepare_inputs_for_vllm(messages, processor)

        # 推理
        outputs = llm.generate([inputs], sampling_params=sampling_params)
        generated_text = outputs[0].outputs[0].text

        print(f"  Raw output: {generated_text[:200]}...")

        # 解析 JSON
        try:
            result = json.loads(generated_text)
            episode_results['objects'].append(result)
            print(f"  ✓ Successfully parsed properties")
        except json.JSONDecodeError as e:
            print(f"  ✗ JSON parsing failed: {e}")
            episode_results['objects'].append({
                'object': obj_name,
                'raw_output': generated_text,
                'error': str(e)
            })

    # 保存结果
    os.makedirs(Path(output_file).parent, exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(episode_results, f, indent=2)

    print(f"Results saved to: {output_file}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Predict object properties for a single episode')
    parser.add_argument('--episode_dir', type=str, required=True,
                        help='Episode directory path')
    parser.add_argument('--output_file', type=str, required=True,
                        help='Output JSON file path')
    parser.add_argument('--task_id', type=str, required=True,
                        help='Task ID')
    parser.add_argument('--episode_id', type=str, required=True,
                        help='Episode ID')
    parser.add_argument('--checkpoint_path', type=str, default='Qwen/Qwen3-VL-8B-Instruct',
                        help='Model checkpoint path')
    parser.add_argument('--camera', type=str, default='head',
                        choices=['head', 'hand_left', 'hand_right'],
                        help='Camera to use')
    parser.add_argument('--frame_idx', type=int, default=0,
                        help='Frame index to use')
    parser.add_argument('--gpu_id', type=str, default=None,
                        help='GPU ID to use')

    args = parser.parse_args()

    # 设置 GPU
    if args.gpu_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id

    infer_episode(
        episode_dir=args.episode_dir,
        output_file=args.output_file,
        task_id=args.task_id,
        episode_id=args.episode_id,
        checkpoint_path=args.checkpoint_path,
        camera=args.camera,
        frame_idx=args.frame_idx
    )
