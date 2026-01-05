# -*- coding: utf-8 -*-
"""
物体属性预测推理脚本（任务级批处理）
一次性处理一个任务的所有 episodes，模型只初始化一次
"""
import torch
import json
import os
from pathlib import Path
from typing import List, Dict
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from tqdm import tqdm

os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

# ==================== 物体属性定义 ====================
OBJECT_PROPERTIES = [
    "mass", "fragility", "deformability", "density", "liquid_capacity",
    "material", "transparency", "contents", "can_contain_liquid", "is_sealed",
]


def extract_objects_from_task_name(task_name: str) -> List[str]:
    """从任务名称中提取物体"""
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
    return found_objects if found_objects else ['object']


def create_scene_analysis_prompt(task_context: str) -> str:
    """创建场景分析和物体属性预测的 prompt"""
    prompt = f"""You are analyzing a robotic manipulation scene.

Task Context: {task_context}

Please analyze the image and identify ONLY the main object(s) that the robot is manipulating or about to manipulate. Focus on:
- Objects being grasped or held by the robot
- Objects that are the target of the manipulation task
- Objects that appear to be the focus of the action

DO NOT include:
- Background objects
- Containers (unless they are being manipulated)
- Environmental objects
- Objects not involved in the manipulation

For each target object, provide these properties:
- mass: Estimate the mass category (light/medium/heavy)
- fragility: How fragile is the object? (fragile/somewhat_fragile/robust)
- deformability: Can it deform? (rigid/semi_deformable/deformable/soft)
- density: Estimate density (low/medium/high)
- liquid_capacity: Can it hold liquid? If yes, how much? (none/small/medium/large)
- material: What is it made of? (plastic/metal/glass/wood/fabric/ceramic/paper/food/other)
- transparency: How transparent is it? (transparent/translucent/opaque)
- contents: What's inside? (empty/liquid/solid/food/unknown)
- can_contain_liquid: Can it contain liquid? (yes/no)
- is_sealed: Is it sealed/closed? (yes/no/not_applicable)

Respond ONLY with a valid JSON array in this exact format:
[
  {{
    "object": "specific name of the manipulated object (e.g., 'red apple', 'plastic water bottle', 'green cucumber')",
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
  }}
]

Important:
- Use specific, descriptive names (e.g., "red tomato" not just "object")
- Typically 1-2 objects per scene (the ones being manipulated)
- If no clear manipulation target, return an empty array []"""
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


def infer_task_batch(
    task_root: str,
    task_id: str,
    output_dir: str,
    checkpoint_path: str = "Qwen/Qwen3-VL-8B-Instruct",
    camera: str = "head",
    frame_idx: int = 0
):
    """
    批量处理一个任务的所有 episodes

    Args:
        task_root: 任务根目录 (e.g., .../task327)
        task_id: 任务 ID
        output_dir: 输出目录
        checkpoint_path: 模型路径
        camera: 摄像头名称
        frame_idx: 帧索引
    """
    print(f"\n{'='*60}")
    print(f"Processing Task {task_id}")
    print(f"Task Root: {task_root}")
    print(f"{'='*60}\n")

    # 扫描所有 episodes
    task_path = Path(task_root)
    episode_dirs = sorted(task_path.glob(f"task{task_id}_ep*"))

    if not episode_dirs:
        print(f"No episodes found for task {task_id}")
        return

    print(f"Found {len(episode_dirs)} episodes")

    # 收集待处理的 episodes
    episodes_to_process = []
    for ep_dir in episode_dirs:
        ep_name = ep_dir.name
        episode_id = ep_name.replace(f"task{task_id}_ep", "")

        # 检查图像是否存在
        image_path = ep_dir / f"{camera}_color" / f"{frame_idx}.png"
        if not image_path.exists():
            print(f"  Skip {ep_name}: Image not found")
            continue

        # 检查是否已完成
        output_file = Path(output_dir) / f"task{task_id}_ep{episode_id}_properties.json"
        if output_file.exists():
            print(f"  Skip {ep_name}: Already processed")
            continue

        episodes_to_process.append({
            'dir': ep_dir,
            'id': episode_id,
            'name': ep_name,
            'image': image_path,
            'output': output_file
        })

    if not episodes_to_process:
        print(f"All episodes already processed!")
        return

    print(f"\n{len(episodes_to_process)} episodes to process")
    print(f"\n{'='*60}")
    print(f"Initializing model (this may take a few minutes)...")
    print(f"{'='*60}\n")

    # 初始化模型 (只初始化一次!)
    processor = AutoProcessor.from_pretrained(checkpoint_path)
    llm = LLM(
        model=checkpoint_path,
        mm_encoder_tp_mode="data",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.4,  # 单进程可以用更多显存
        max_model_len=4096,
        seed=0
    )
    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=512,
        top_k=-1,
        stop_token_ids=[],
    )

    print(f"✓ Model initialized!\n")

    # 假设任务名称
    task_name = f"Task {task_id}"

    # 批量处理所有 episodes
    for ep_info in tqdm(episodes_to_process, desc=f"Task {task_id}"):
        episode_id = ep_info['id']
        image_path = ep_info['image']
        output_file = ep_info['output']

        # 构建场景分析 prompt（一次性识别所有物体）
        prompt = create_scene_analysis_prompt(task_name)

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
        episode_results = {
            'task_id': task_id,
            'episode_id': episode_id,
            'episode_dir': str(ep_info['dir']),
            'image_path': str(image_path),
            'task_name': task_name,
            'objects': []
        }

        try:
            outputs = llm.generate([inputs], sampling_params=sampling_params)
            generated_text = outputs[0].outputs[0].text

            # 解析 JSON 数组
            objects_list = json.loads(generated_text)

            # 确保是列表
            if isinstance(objects_list, list):
                episode_results['objects'] = objects_list
            elif isinstance(objects_list, dict):
                # 如果模型返回单个对象，转换为列表
                episode_results['objects'] = [objects_list]
            else:
                episode_results['objects'] = []
                episode_results['parsing_error'] = f"Unexpected type: {type(objects_list)}"
                episode_results['raw_output'] = generated_text

        except json.JSONDecodeError as e:
            episode_results['objects'] = []
            episode_results['json_error'] = str(e)
            episode_results['raw_output'] = generated_text
        except Exception as e:
            episode_results['objects'] = []
            episode_results['error'] = str(e)

        # 保存结果
        os.makedirs(output_file.parent, exist_ok=True)
        with open(output_file, 'w') as f:
            json.dump(episode_results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Task {task_id} completed!")
    print(f"Processed {len(episodes_to_process)} episodes")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Batch predict object properties for a task')
    parser.add_argument('--task_root', type=str, required=True,
                        help='Task root directory')
    parser.add_argument('--task_id', type=str, required=True,
                        help='Task ID')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory')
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

    infer_task_batch(
        task_root=args.task_root,
        task_id=args.task_id,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint_path,
        camera=args.camera,
        frame_idx=args.frame_idx
    )
