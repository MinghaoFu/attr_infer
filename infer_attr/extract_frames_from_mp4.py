#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从 Agibot 数据集的 MP4 视频中提取帧
"""
import os
import cv2
from pathlib import Path
from tqdm import tqdm
import argparse


def extract_frames_from_video(video_path: str, output_dir: str, frame_indices: list = None):
    """
    从视频中提取指定帧

    Args:
        video_path: 视频文件路径
        output_dir: 输出目录
        frame_indices: 要提取的帧索引列表，None 表示提取所有帧
    """
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"Video: {video_path}")
    print(f"Total frames: {total_frames}, FPS: {fps}")

    if frame_indices is None:
        frame_indices = range(total_frames)

    extracted_count = 0
    for frame_idx in tqdm(frame_indices, desc="Extracting frames"):
        if frame_idx >= total_frames:
            print(f"Warning: Frame {frame_idx} exceeds total frames {total_frames}")
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        if ret:
            output_path = os.path.join(output_dir, f"{frame_idx}.png")
            cv2.imwrite(output_path, frame)
            extracted_count += 1
        else:
            print(f"Warning: Failed to read frame {frame_idx}")

    cap.release()
    print(f"Extracted {extracted_count} frames to {output_dir}")


def extract_frames_for_episode(observations_root: str, task_id: str, episode_id: str,
                                 cameras: list = ['head', 'hand_left', 'hand_right'],
                                 frame_indices: list = None):
    """
    为一个 episode 提取所有摄像头的帧

    Args:
        observations_root: observations 根目录
        task_id: 任务 ID
        episode_id: episode ID
        cameras: 摄像头列表
        frame_indices: 要提取的帧索引
    """
    episode_dir = Path(observations_root) / task_id / episode_id / "videos"

    for camera in cameras:
        video_path = episode_dir / f"{camera}_color.mp4"

        if not video_path.exists():
            print(f"Warning: Video not found: {video_path}")
            continue

        output_dir = episode_dir / f"{camera}_frames"
        extract_frames_from_video(str(video_path), str(output_dir), frame_indices)


def extract_frames_for_task(observations_root: str, task_id: str,
                              cameras: list = ['head', 'hand_left', 'hand_right'],
                              frame_indices: list = None, episode_ids: list = None):
    """
    为整个任务的所有 episode 提取帧

    Args:
        observations_root: observations 根目录
        task_id: 任务 ID
        cameras: 摄像头列表
        frame_indices: 要提取的帧索引
        episode_ids: 指定的 episode ID 列表，None 表示处理所有
    """
    task_dir = Path(observations_root) / task_id

    if not task_dir.exists():
        print(f"Error: Task directory not found: {task_dir}")
        return

    # 获取所有 episode
    if episode_ids is None:
        episode_dirs = sorted([d.name for d in task_dir.iterdir() if d.is_dir()])
    else:
        episode_dirs = [str(ep_id) for ep_id in episode_ids]

    print(f"Processing task {task_id} with {len(episode_dirs)} episodes")

    for episode_id in episode_dirs:
        print(f"\n{'='*60}")
        print(f"Processing Episode {episode_id}")
        print(f"{'='*60}")

        extract_frames_for_episode(observations_root, task_id, episode_id, cameras, frame_indices)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract frames from Agibot MP4 videos')
    parser.add_argument('--observations_root', type=str, required=True,
                        help='Root directory of observations')
    parser.add_argument('--task_id', type=str, required=True,
                        help='Task ID to process')
    parser.add_argument('--episode_ids', type=str, nargs='+', default=None,
                        help='Specific episode IDs to process (default: all)')
    parser.add_argument('--cameras', type=str, nargs='+',
                        default=['head', 'hand_left', 'hand_right'],
                        help='Cameras to extract')
    parser.add_argument('--frame_indices', type=int, nargs='+', default=None,
                        help='Specific frame indices to extract (default: first frame only)')
    parser.add_argument('--extract_all', action='store_true',
                        help='Extract all frames instead of just first frame')

    args = parser.parse_args()

    # 如果没有指定帧索引且不是提取全部，默认只提取第0帧
    if args.frame_indices is None and not args.extract_all:
        frame_indices = [0]
    elif args.extract_all:
        frame_indices = None
    else:
        frame_indices = args.frame_indices

    extract_frames_for_task(
        observations_root=args.observations_root,
        task_id=args.task_id,
        cameras=args.cameras,
        frame_indices=frame_indices,
        episode_ids=args.episode_ids
    )
