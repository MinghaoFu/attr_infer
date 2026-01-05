from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def parse_timestamp_from_name(name: str) -> datetime | None:
    patterns = [
        r"(?P<y>\d{4})[._-]?(?P<m>\d{2})[._-]?(?P<d>\d{2})[._-]?(?P<h>\d{2})?(?P<mi>\d{2})?(?P<s>\d{2})?",
        r"(?P<y>\d{4})[._-]?(?P<m>\d{2})[._-]?(?P<d>\d{2})",
    ]
    for pattern in patterns:
        match = re.search(pattern, name)
        if not match:
            continue
        parts = match.groupdict()
        try:
            year = int(parts["y"])
            month = int(parts["m"])
            day = int(parts["d"])
            hour = int(parts.get("h") or 0)
            minute = int(parts.get("mi") or 0)
            second = int(parts.get("s") or 0)
            return datetime(year, month, day, hour, minute, second)
        except ValueError:
            continue
    return None


def run_ffprobe(path: str, entries: str) -> str:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        entries,
        "-of",
        "default=nw=1:nk=1",
        path,
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def get_media_size(path: str) -> tuple[int, int]:
    output = run_ffprobe(path, "stream=width,height")
    parts = output.splitlines()
    if len(parts) >= 2:
        return int(parts[0]), int(parts[1])
    if len(parts) == 1 and "x" in parts[0]:
        width, height = parts[0].split("x")
        return int(width), int(height)
    raise RuntimeError(f"Failed to read media size for {path}")


def get_media_duration(path: str) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=nw=1:nk=1",
        path,
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return float(result.stdout.strip())


def choose_order_key(path: Path, order_mode: str) -> tuple:
    if order_mode == "name":
        return (path.name.lower(),)
    if order_mode == "mtime":
        return (path.stat().st_mtime, path.name.lower())
    timestamp = parse_timestamp_from_name(path.name)
    if timestamp:
        return (timestamp.timestamp(), path.name.lower())
    return (path.stat().st_mtime, path.name.lower())


def collect_media(input_dir: str, order_mode: str) -> list[dict]:
    items = []
    for entry in sorted(Path(input_dir).iterdir()):
        if not entry.is_file():
            continue
        ext = entry.suffix.lower()
        if ext in IMAGE_EXTS:
            items.append({"path": str(entry), "type": "image"})
        elif ext in VIDEO_EXTS:
            items.append({"path": str(entry), "type": "video"})
    if not items:
        raise RuntimeError(f"No images or videos found in {input_dir}")
    items.sort(key=lambda item: choose_order_key(Path(item["path"]), order_mode))
    return items


def escape_drawtext(text: str) -> str:
    return text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'").replace(",", "\\,")


def find_font_path() -> str | None:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def build_scale_filter(width: int, height: int) -> str:
    return (
        f"scale=w={width}:h={height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,format=yuv420p"
    )


def render_image_segment(
    image_path: str,
    output_path: str,
    duration: float,
    fps: int,
    width: int,
    height: int,
) -> None:
    vf = build_scale_filter(width, height)
    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-t",
        f"{duration:.3f}",
        "-i",
        image_path,
        "-vf",
        vf,
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        output_path,
    ]
    subprocess.run(cmd, check=True)


def render_video_segment(
    video_path: str,
    output_path: str,
    start: float,
    duration: float,
    fps: int,
    width: int,
    height: int,
    keep_audio: bool,
) -> None:
    vf = build_scale_filter(width, height)
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        video_path,
        "-vf",
        vf,
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
    ]
    if not keep_audio:
        cmd.append("-an")
    cmd.append(output_path)
    subprocess.run(cmd, check=True)


def render_title_card(
    text: str,
    output_path: str,
    duration: float,
    fps: int,
    width: int,
    height: int,
    font_path: str | None,
) -> None:
    escaped = escape_drawtext(text)
    drawtext = f"drawtext=text='{escaped}':fontsize=64:fontcolor=white:x=(w-text_w)/2:y=(h-text_h)/2"
    if font_path:
        drawtext = f"{drawtext}:fontfile={font_path}"
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=black:s={width}x{height}:d={duration:.3f}",
        "-vf",
        drawtext,
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        output_path,
    ]
    subprocess.run(cmd, check=True)


def create_showy_video(
    input_dir: str,
    output_path: str,
    prompt: str | None,
    order_mode: str,
    fps: int,
    image_duration: float,
    max_video_sec: float,
    min_video_sec: float,
    width: int,
    height: int,
    keep_audio: bool,
    keep_temp: bool,
) -> None:
    items = collect_media(input_dir, order_mode)
    os.makedirs(Path(output_path).parent, exist_ok=True)
    temp_dir = tempfile.mkdtemp(prefix="showy_", dir=Path(output_path).parent)

    try:
        segments = []
        if prompt:
            title_path = str(Path(temp_dir) / "segment_000_title.mp4")
            render_title_card(
                prompt, title_path, duration=1.5, fps=fps, width=width, height=height, font_path=find_font_path()
            )
            segments.append(title_path)

        seg_index = len(segments)
        for item in items:
            src = item["path"]
            out_path = str(Path(temp_dir) / f"segment_{seg_index:03d}.mp4")
            if item["type"] == "image":
                render_image_segment(src, out_path, image_duration, fps, width, height)
            else:
                duration = get_media_duration(src)
                clip_len = max(min_video_sec, min(duration, max_video_sec))
                if duration <= clip_len:
                    start = 0.0
                else:
                    start = max(0.0, (duration - clip_len) / 2.0)
                render_video_segment(src, out_path, start, clip_len, fps, width, height, keep_audio)
            segments.append(out_path)
            seg_index += 1

        concat_list = Path(temp_dir) / "concat.txt"
        with open(concat_list, "w") as f:
            for seg in segments:
                f.write(f"file '{seg}'\n")

        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
            "-movflags",
            "+faststart",
            output_path,
        ]
        subprocess.run(cmd, check=True)
    finally:
        if not keep_temp:
            shutil.rmtree(temp_dir, ignore_errors=True)


def resolve_hf_snapshot(model_dir: Path) -> str | None:
    snapshots_dir = model_dir / "snapshots"
    if not snapshots_dir.exists():
        return None
    snapshots = sorted(p for p in snapshots_dir.iterdir() if p.is_dir())
    if not snapshots:
        return None
    return str(snapshots[-1])


def resolve_clip_weights_path() -> str | None:
    base = Path.home() / ".cache" / "huggingface" / "hub" / "models--timm--vit_base_patch32_clip_224.openai"
    snapshot = resolve_hf_snapshot(base)
    if not snapshot:
        return None
    weight_path = Path(snapshot) / "open_clip_model.safetensors"
    return str(weight_path) if weight_path.exists() else None


def load_task_info(task_json_path: str) -> List[Dict]:
    with open(task_json_path, "r") as f:
        return json.load(f)


def extract_objects_from_action(action_text: str) -> List[str]:
    action_verbs = [
        "retrieve", "place", "pick", "put", "grasp", "hold",
        "move", "transfer", "grab", "take", "insert", "remove",
        "grip", "open", "close", "hang"
    ]
    objects = []
    text_lower = action_text.lower()
    for verb in action_verbs:
        pattern = rf"\b{verb}\s+(?:the\s+)?(?:held\s+)?(\w+)"
        matches = re.findall(pattern, text_lower)
        objects.extend(matches)

    filter_words = {"from", "into", "in", "on", "to", "the", "a", "an", "held"}
    return [obj for obj in set(objects) if obj not in filter_words]


def get_target_objects_from_episode(episode_info: Dict) -> List[str]:
    all_objects = []
    action_configs = episode_info["label_info"]["action_config"]
    for action in action_configs:
        all_objects.extend(extract_objects_from_action(action["action_text"]))
    return list(set(all_objects))


def get_episode_video(observations_root: str, task_id: str, episode_id: str, camera: str) -> str:
    return str(Path(observations_root) / task_id / episode_id / "videos" / f"{camera}_color.mp4")


def read_video_frame(video_path: str, frame_mode: str = "middle", detect_nframes: int = 8) -> Tuple[np.ndarray, int]:
    import numpy as np
    import torch
    from qwen_vl_utils import process_vision_info
    from torchvision import io as tv_io

    try:
        pts, fps = tv_io.read_video_timestamps(video_path, pts_unit="sec")
        if not pts:
            raise RuntimeError("No timestamps")
        total_frames = len(pts)
        frame_idx = 0 if frame_mode == "first" else total_frames // 2
        t = float(pts[frame_idx])
        end_t = t + (1.0 / fps if fps else 0.05)
        video, _, _ = tv_io.read_video(
            video_path,
            start_pts=t,
            end_pts=end_t,
            pts_unit="sec",
            output_format="TCHW",
        )
        if video.numel() == 0:
            raise RuntimeError("Empty frame decode")
        frame = video[0].permute(1, 2, 0).cpu().numpy()
        return frame.astype(np.uint8), frame_idx
    except Exception:
        messages = [{
            "role": "user",
            "content": [{"type": "video", "video": video_path, "nframes": detect_nframes}],
        }]
        _, video_inputs = process_vision_info(messages)
        if not video_inputs:
            raise RuntimeError(f"Failed to decode video: {video_path}")
        video_tensor = video_inputs[0]
        total_frames = int(video_tensor.shape[0])
        if total_frames <= 0:
            raise RuntimeError(f"Invalid frame count for video: {video_path}")
        frame_idx = 0 if frame_mode == "first" else total_frames // 2
        frame = video_tensor[frame_idx].permute(1, 2, 0).cpu().numpy()
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        return frame, frame_idx


def create_object_property_prompt(object_name: str, task_context: str) -> str:
    prompt = f"""You are analyzing objects in a robotic manipulation task.

Task Context: {task_context}

Object to analyze: {object_name}

Please predict the following properties of this object based on the video and task context. Provide your answer in JSON format.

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


def create_relevance_prompt(object_name: str, task_context: str) -> str:
    return f"""You are analyzing a robotic manipulation task.

Task Context: {task_context}

Question: Is the object in the image the one directly manipulated by the robot gripper, and is it the target object "{object_name}"?

Respond ONLY with one of: yes or no."""


def run_yolo(yolo_model: YOLO, frame_rgb: np.ndarray, conf: float, imgsz: int) -> List[Dict]:
    import numpy as np

    results = yolo_model.predict(frame_rgb, conf=conf, imgsz=imgsz, verbose=False)
    if not results:
        return []

    dets = []
    boxes = results[0].boxes
    if boxes is None:
        return []
    for box in boxes:
        xyxy = box.xyxy[0].cpu().numpy().astype(float)
        dets.append({
            "bbox": xyxy.tolist(),
            "conf": float(box.conf[0].item()),
            "cls": int(box.cls[0].item()),
        })
    return dets


def crop_bbox(frame_rgb: np.ndarray, bbox: List[float]) -> Image.Image | None:
    from PIL import Image

    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame_rgb.shape[1] - 1, x2)
    y2 = min(frame_rgb.shape[0] - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return Image.fromarray(crop)


def run_qwen_image_text(model, processor, image: Image.Image, prompt: str, max_new_tokens: int = 256) -> str:
    import torch
    from qwen_vl_utils import process_vision_info

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    return processor.decode(generated_ids, skip_special_tokens=True).strip()


def run_clip_match(
    clip_model,
    clip_preprocess,
    clip_tokenizer,
    frame_rgb: np.ndarray,
    detections: List[Dict],
    target_objects: List[str],
    task_context: str,
    device: str,
    sim_threshold: float,
) -> Dict[str, Dict]:
    import numpy as np
    import torch
    from PIL import Image

    if not detections or not target_objects:
        return {}

    crops = []
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame_rgb.shape[1] - 1, x2)
        y2 = min(frame_rgb.shape[0] - 1, y2)
        crop = frame_rgb[y1:y2, x1:x2]
        if crop.size == 0:
            crops.append(None)
        else:
            crops.append(Image.fromarray(crop))

    valid_indices = [i for i, c in enumerate(crops) if c is not None]
    if not valid_indices:
        return {}

    images = torch.stack([clip_preprocess(crops[i]) for i in valid_indices]).to(device)
    with torch.no_grad():
        image_features = clip_model.encode_image(images)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

    text_prompts = [
        f"the object being directly manipulated by the gripper: {obj} in a robotic task ({task_context})"
        for obj in target_objects
    ]
    text_tokens = clip_tokenizer(text_prompts).to(device)
    with torch.no_grad():
        text_features = clip_model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    sims = image_features @ text_features.T
    sims = sims.cpu().numpy()

    assigned = {}
    used_boxes = set()
    for obj_idx, obj in enumerate(target_objects):
        best_sim = -1.0
        best_det_idx = None
        for local_i, det_idx in enumerate(valid_indices):
            if det_idx in used_boxes:
                continue
            sim = float(sims[local_i, obj_idx])
            if sim > best_sim:
                best_sim = sim
                best_det_idx = det_idx
        if best_det_idx is not None and best_sim >= sim_threshold:
            used_boxes.add(best_det_idx)
            assigned[obj] = {
                "bbox": detections[best_det_idx]["bbox"],
                "score": best_sim,
                "det_conf": detections[best_det_idx]["conf"],
            }
    return assigned


def draw_annotations(
    frame_rgb: np.ndarray,
    annotations: Dict[str, Dict],
    properties: Dict[str, Dict],
    font_size: int,
) -> Image.Image:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(image)
    try:
        font_path_candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        ]
        font_path = next((p for p in font_path_candidates if Path(p).exists()), None)
        font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
    except Exception:
        font = None

    palette = [
        (255, 70, 70),
        (70, 180, 255),
        (120, 255, 120),
        (255, 200, 80),
        (200, 120, 255),
    ]

    for i, (obj, info) in enumerate(annotations.items()):
        color = palette[i % len(palette)]
        x1, y1, x2, y2 = [int(v) for v in info["bbox"]]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        props = properties.get(obj, {})
        text_lines = [obj]
        if "properties" in props:
            for k, v in props["properties"].items():
                text_lines.append(f"{k}: {v}")
        text = "\n".join(text_lines)
        text_x = x2 + 6 if x2 + 6 < image.width - 200 else x1
        text_y = y1
        draw.multiline_text((text_x, text_y), text, fill=color, font=font)

    return image


def infer_object_properties_video_yolo_clip(
    task_json_path: str,
    observations_root: str,
    output_dir: str,
    checkpoint_path: str,
    camera: str,
    yolo_model_path: str,
    clip_model_name: str,
    clip_pretrained: str,
    yolo_conf: float,
    yolo_imgsz: int,
    clip_sim_threshold: float,
    font_size: int,
    frame_mode: str,
    detect_nframes: int,
    fps: float | None,
    min_frames: int | None,
    max_frames: int | None,
    nframes: int | None,
    video_start: float | None,
    video_end: float | None,
    episode_ids: set[str] | None,
    max_episodes: int | None,
    offline: bool,
) -> None:
    import open_clip
    import torch
    from transformers import AutoProcessor, AutoModelForVision2Seq
    from ultralytics import YOLO

    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(output_dir, exist_ok=True)
    annotated_dir = Path(output_dir) / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading task info from: {task_json_path}")
    task_data = load_task_info(task_json_path)
    task_id = Path(task_json_path).stem.replace("task_", "")

    print(f"Initializing YOLO: {yolo_model_path}")
    yolo_model = YOLO(yolo_model_path)

    if offline and clip_pretrained == "openai":
        local_clip = resolve_clip_weights_path()
        if local_clip:
            clip_pretrained = local_clip

    print(f"Initializing CLIP: {clip_model_name} ({clip_pretrained})")
    try:
        clip_model, clip_preprocess, _ = open_clip.create_model_and_transforms(
            clip_model_name, pretrained=clip_pretrained
        )
        clip_tokenizer = open_clip.get_tokenizer(clip_model_name)
        clip_model = clip_model.to(device).eval()
    except Exception as exc:
        raise RuntimeError(
            "Failed to load CLIP weights. If offline, make sure the weights are cached or "
            "provide a local path via --clip_pretrained."
        ) from exc

    if offline and checkpoint_path.startswith("Qwen/"):
        cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-VL-8B-Instruct"
        local_snapshot = resolve_hf_snapshot(cache_dir)
        if local_snapshot:
            checkpoint_path = local_snapshot

    print(f"Initializing Qwen3-VL: {checkpoint_path}")
    processor = AutoProcessor.from_pretrained(
        checkpoint_path, local_files_only=offline
    )
    model = AutoModelForVision2Seq.from_pretrained(
        checkpoint_path,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=offline,
    )

    all_results = []
    processed_count = 0

    for episode_info in task_data:
        episode_id = str(episode_info["episode_id"])
        if episode_ids is not None and episode_id not in episode_ids:
            continue

        task_name = episode_info["task_name"]
        print(f"\n{'=' * 60}")
        print(f"Processing Task {task_id}, Episode {episode_id}")
        print(f"Task Name: {task_name}")

        target_objects = get_target_objects_from_episode(episode_info)
        print(f"Target Objects: {target_objects}")
        if not target_objects:
            print("No objects found, skipping...")
            continue

        video_path = get_episode_video(observations_root, task_id, episode_id, camera)
        if not Path(video_path).exists():
            print(f"Warning: Video not found at {video_path}, skipping...")
            continue

        try:
            frame_rgb, frame_idx = read_video_frame(
                video_path, frame_mode=frame_mode, detect_nframes=detect_nframes
            )
        except Exception as exc:
            print(f"Warning: failed to read frame from {video_path}: {exc}")
            continue

        detections = run_yolo(yolo_model, frame_rgb, yolo_conf, yolo_imgsz)
        if not detections:
            print("No detections from YOLO, skipping...")
            continue

        assignments = run_clip_match(
            clip_model,
            clip_preprocess,
            clip_tokenizer,
            frame_rgb,
            detections,
            target_objects,
            task_name,
            device,
            clip_sim_threshold,
        )
        if not assignments:
            print("No task-relevant objects matched by CLIP, skipping...")
            continue

        episode_results = {
            "task_id": task_id,
            "episode_id": episode_id,
            "task_name": task_name,
            "frame_index": frame_idx,
            "objects": [],
        }

        properties_by_name: Dict[str, Dict] = {}
        best_obj = max(assignments.keys(), key=lambda k: assignments[k]["score"])
        for obj_name in assignments.keys():
            bbox = assignments[obj_name]["bbox"]
            crop = crop_bbox(frame_rgb, bbox)
            if crop is None:
                continue

            relevance_prompt = create_relevance_prompt(obj_name, task_name)
            relevance = run_qwen_image_text(model, processor, crop, relevance_prompt, max_new_tokens=8)
            rel_text = relevance.lower().strip()
            if "yes" not in rel_text:
                continue

            prompt = create_object_property_prompt(obj_name, task_name)
            generated_text = run_qwen_image_text(model, processor, crop, prompt, max_new_tokens=512)

            try:
                result = json.loads(generated_text)
            except json.JSONDecodeError:
                result = {
                    "object": obj_name,
                    "raw_output": generated_text,
                    "error": "json_parse_failed",
                }

            properties_by_name[obj_name] = result
            episode_results["objects"].append({
                "object": obj_name,
                "bbox": bbox,
                "clip_score": assignments[obj_name]["score"],
                "det_conf": assignments[obj_name]["det_conf"],
                "relevance": relevance,
                "properties": result.get("properties"),
                "raw_output": result.get("raw_output"),
                "error": result.get("error"),
            })

        if not episode_results["objects"] and best_obj in assignments:
            bbox = assignments[best_obj]["bbox"]
            crop = crop_bbox(frame_rgb, bbox)
            if crop is not None:
                prompt = create_object_property_prompt(best_obj, task_name)
                generated_text = run_qwen_image_text(model, processor, crop, prompt, max_new_tokens=512)
                try:
                    result = json.loads(generated_text)
                except json.JSONDecodeError:
                    result = {
                        "object": best_obj,
                        "raw_output": generated_text,
                        "error": "json_parse_failed",
                    }
                properties_by_name[best_obj] = result
                episode_results["objects"].append({
                    "object": best_obj,
                    "bbox": bbox,
                    "clip_score": assignments[best_obj]["score"],
                    "det_conf": assignments[best_obj]["det_conf"],
                    "relevance": "fallback_clip_top1",
                    "properties": result.get("properties"),
                    "raw_output": result.get("raw_output"),
                    "error": result.get("error"),
                })

        if not episode_results["objects"]:
            print("No task-relevant objects after Qwen filter, skipping annotation...")
            continue

        filtered_assignments = {
            obj: assignments[obj] for obj in properties_by_name.keys() if obj in assignments
        }
        annotated = draw_annotations(frame_rgb, filtered_assignments, properties_by_name, font_size)
        out_img_path = annotated_dir / f"task{task_id}_ep{episode_id}_frame{frame_idx}.png"
        annotated.save(out_img_path)
        print(f"Annotated frame saved: {out_img_path}")

        all_results.append(episode_results)
        processed_count += 1
        if max_episodes is not None and processed_count >= max_episodes:
            break

    output_path = Path(output_dir) / f"object_properties_task_{task_id}.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Results saved to: {output_path}")
    print(f"Total episodes processed: {len(all_results)}")


def main() -> None:
    if "--showy" in sys.argv or "--showy_dir" in sys.argv:
        parser = argparse.ArgumentParser(
            description="Create a Showy朋友圈视频 from images and videos in a directory."
        )
        parser.add_argument("--showy", action="store_true", help="Enable Showy video assembly mode")
        parser.add_argument("--showy_dir", type=str, required=True, help="Directory with images/videos")
        parser.add_argument("--output", type=str, required=True, help="Output video path")
        parser.add_argument("--prompt", type=str, default=None, help="Optional title text")
        parser.add_argument("--order", type=str, default="auto", choices=["auto", "name", "mtime"])
        parser.add_argument("--fps", type=int, default=30)
        parser.add_argument("--image_duration", type=float, default=2.0)
        parser.add_argument("--max_video_sec", type=float, default=6.0)
        parser.add_argument("--min_video_sec", type=float, default=2.0)
        parser.add_argument("--width", type=int, default=1080)
        parser.add_argument("--height", type=int, default=1920)
        parser.add_argument("--keep_audio", action="store_true")
        parser.add_argument("--keep_temp", action="store_true")
        args = parser.parse_args()
        create_showy_video(
            input_dir=args.showy_dir,
            output_path=args.output,
            prompt=args.prompt,
            order_mode=args.order,
            fps=args.fps,
            image_duration=args.image_duration,
            max_video_sec=args.max_video_sec,
            min_video_sec=args.min_video_sec,
            width=args.width,
            height=args.height,
            keep_audio=args.keep_audio,
            keep_temp=args.keep_temp,
        )
        return

    parser = argparse.ArgumentParser(
        description="Infer object properties from video with YOLO + CLIP filtering."
    )
    parser.add_argument("--task_json", type=str, required=True)
    parser.add_argument("--observations_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./object_properties_output")
    parser.add_argument("--checkpoint_path", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--camera", type=str, default="head", choices=["head", "hand_left", "hand_right"])
    parser.add_argument("--yolo_model", type=str, default="yolov8n.pt")
    parser.add_argument("--yolo_conf", type=float, default=0.25)
    parser.add_argument("--yolo_imgsz", type=int, default=640)
    parser.add_argument("--clip_model", type=str, default="ViT-B-32")
    parser.add_argument("--clip_pretrained", type=str, default="openai")
    parser.add_argument("--clip_sim_threshold", type=float, default=0.2)
    parser.add_argument("--font_size", type=int, default=12,
                        help="Font size for annotation text")
    parser.add_argument("--frame_mode", type=str, default="middle", choices=["middle", "first"])
    parser.add_argument("--detect_nframes", type=int, default=8,
                        help="Number of sampled frames for detection decoding")
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--min_frames", type=int, default=None)
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--nframes", type=int, default=None)
    parser.add_argument("--video_start", type=float, default=None)
    parser.add_argument("--video_end", type=float, default=None)
    parser.add_argument("--episode_ids", type=str, default=None)
    parser.add_argument("--max_episodes", type=int, default=None)
    parser.add_argument("--offline", action="store_true",
                        help="Run in offline mode (no HF downloads)")

    args = parser.parse_args()
    episode_ids = set(args.episode_ids.split(",")) if args.episode_ids else None

    infer_object_properties_video_yolo_clip(
        task_json_path=args.task_json,
        observations_root=args.observations_root,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint_path,
        camera=args.camera,
        yolo_model_path=args.yolo_model,
        clip_model_name=args.clip_model,
        clip_pretrained=args.clip_pretrained,
        yolo_conf=args.yolo_conf,
        yolo_imgsz=args.yolo_imgsz,
        clip_sim_threshold=args.clip_sim_threshold,
        font_size=args.font_size,
        frame_mode=args.frame_mode,
        detect_nframes=args.detect_nframes,
        fps=args.fps,
        min_frames=args.min_frames,
        max_frames=args.max_frames,
        nframes=args.nframes,
        video_start=args.video_start,
        video_end=args.video_end,
        episode_ids=episode_ids,
        max_episodes=args.max_episodes,
        offline=args.offline,
    )


if __name__ == "__main__":
    main()
