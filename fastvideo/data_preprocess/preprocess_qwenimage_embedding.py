import argparse
import torch
from accelerate.logging import get_logger
from fastvideo.models.mochi_hf.pipeline_mochi import MochiPipeline
from diffusers.utils import export_to_video
import json
import os
import torch.distributed as dist
import traceback

logger = get_logger(__name__)
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
from fastvideo.utils.load import load_text_encoder, load_vae
from diffusers.video_processor import VideoProcessor
from tqdm import tqdm
import re
from diffusers import DiffusionPipeline 
import torch.nn.functional as F

def contains_chinese(text):
    """검사 문자열에 중국어 문자가 포함되어 있는지"""
    return bool(re.search(r'[\u4e00-\u9fff]', text))

class T5dataset(Dataset):
    def __init__(
        self, txt_path, vae_debug,
    ):
        self.txt_path = txt_path
        self.vae_debug = vae_debug
        with open(self.txt_path, "r", encoding="utf-8") as f:
            self.train_dataset = [
                line for line in f.read().splitlines() 
                if not contains_chinese(line) and line.strip()  # 빈 줄도 필터링
            ]

    def __getitem__(self, idx):
        caption = self.train_dataset[idx]
        filename = str(idx)
        if self.vae_debug:
            latents = torch.load(
                os.path.join(
                    args.output_dir, "latent", self.train_dataset[idx]["latent_path"]
                ),
                map_location="cpu",
            )
        else:
            latents = []

        return dict(caption=caption, latents=latents, filename=filename, idx=idx)

    def __len__(self):
        return len(self.train_dataset)


def main(args):
    local_rank = int(os.getenv("RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    print("world_size", world_size, "local rank", local_rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(local_rank)
    
    if not dist.is_initialized():
        dist.init_process_group(
            backend="nccl", init_method="env://", world_size=world_size, rank=local_rank
        )

    # Create all necessary directories with better error handling
    try:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, "prompt_embed"), exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, "prompt_attention_mask"), exist_ok=True)
        
        # Verify directories were created
        if not os.path.exists(os.path.join(args.output_dir, "prompt_embed")):
            raise RuntimeError(f"Failed to create directory: {os.path.join(args.output_dir, 'prompt_embed')}")
        if not os.path.exists(os.path.join(args.output_dir, "prompt_attention_mask")):
            raise RuntimeError(f"Failed to create directory: {os.path.join(args.output_dir, 'prompt_attention_mask')}")
            
        print(f"Rank {local_rank}: Successfully created directories in {args.output_dir}")
        
    except Exception as e:
        print(f"Rank {local_rank}: Error creating directories: {str(e)}")
        print(f"Current working directory: {os.getcwd()}")
        print(f"Output directory path: {args.output_dir}")
        print(f"Absolute path: {os.path.abspath(args.output_dir)}")
        
        # Try to create with absolute path
        abs_output_dir = os.path.abspath(args.output_dir)
        os.makedirs(abs_output_dir, exist_ok=True)
        os.makedirs(os.path.join(abs_output_dir, "prompt_embed"), exist_ok=True)
        os.makedirs(os.path.join(abs_output_dir, "prompt_attention_mask"), exist_ok=True)
        
        args.output_dir = abs_output_dir  # Update to use absolute path
        print(f"Created directories using absolute path: {abs_output_dir}")
    
    # 체크포인트 파일 경로
    checkpoint_file = os.path.join(args.output_dir, f"checkpoint_rank{local_rank}.json")
    processed_indices = set()
    
    # 이전에 처리한 인덱스 로드
    if os.path.exists(checkpoint_file) and args.resume:
        with open(checkpoint_file, "r") as f:
            checkpoint_data = json.load(f)
            processed_indices = set(checkpoint_data.get("processed_indices", []))
            print(f"Rank {local_rank}: Resuming from checkpoint, {len(processed_indices)} already processed")

    latents_txt_path = args.prompt_dir
    train_dataset = T5dataset(latents_txt_path, args.vae_debug)
    
    sampler = DistributedSampler(
        train_dataset, rank=local_rank, num_replicas=world_size, shuffle=False
    )
    train_dataloader = DataLoader(
        train_dataset,
        sampler=sampler,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
    )
    
    pipe = DiffusionPipeline.from_pretrained("data/qwenimage", torch_dtype=torch.bfloat16)
    pipe = pipe.to(device)
    
    json_data = []
    failed_indices = []
    
    # Progress bar with better error handling
    pbar = tqdm(enumerate(train_dataloader), 
                total=len(train_dataloader), 
                disable=local_rank != 0,
                desc=f"Rank {local_rank}")
    
    for batch_idx, data in pbar:
        try:
            # Skip if already processed
            current_idx = data["idx"][0].item() if torch.is_tensor(data["idx"][0]) else data["idx"][0]
            if current_idx in processed_indices:
                continue
            
            with torch.inference_mode():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # Add timeout and error handling for encoding
                    try:
                        prompt_embeds, prompt_attention_mask = pipe.encode_prompt(
                            prompt=data["caption"],
                        )
                    except Exception as e:
                        print(f"Rank {local_rank}: Error encoding batch {batch_idx}, caption: {data['caption'][:100]}...")
                        print(f"Error: {str(e)}")
                        failed_indices.append(current_idx)
                        continue

                    # Padding logic
                    original_length = prompt_embeds.shape[1]
                    target_length = 1024
                    
                    if original_length > target_length:
                        # Truncate if longer than target
                        prompt_embeds = prompt_embeds[:, :target_length, :]
                        prompt_attention_mask = prompt_attention_mask[:, :target_length]
                        original_length = target_length
                    else:
                        # Pad if shorter
                        pad_len = target_length - original_length
                        prompt_embeds = F.pad(prompt_embeds, (0, 0, 0, pad_len), "constant", 0)
                        prompt_attention_mask = F.pad(prompt_attention_mask, (0, pad_len), "constant", 0)

                    if args.vae_debug:
                        latents = data["latents"]
                    
                    for idx, video_name in enumerate(data["filename"]):
                        prompt_embed_path = os.path.join(
                            args.output_dir, "prompt_embed", video_name + ".pt"
                        )
                        prompt_attention_mask_path = os.path.join(
                            args.output_dir, "prompt_attention_mask", video_name + ".pt"
                        )
                        
                        # Save tensors
                        torch.save(prompt_embeds[idx].cpu(), prompt_embed_path)  # Move to CPU before saving
                        torch.save(prompt_attention_mask[idx].cpu(), prompt_attention_mask_path)
                        
                        item = {}
                        item["prompt_embed_path"] = video_name + ".pt"
                        item["prompt_attention_mask"] = video_name + ".pt"
                        item["caption"] = data["caption"][idx]
                        item["original_length"] = original_length
                        json_data.append(item)
                    
                    # Update processed indices
                    processed_indices.add(current_idx)
                    
                    # Save checkpoint every 1000 iterations
                    if batch_idx % 1000 == 0:
                        with open(checkpoint_file, "w") as f:
                            json.dump({
                                "processed_indices": list(processed_indices),
                                "failed_indices": failed_indices
                            }, f)
                        
                        # Clear CUDA cache periodically
                        if batch_idx % 5000 == 0:
                            torch.cuda.empty_cache()
                            
        except Exception as e:
            print(f"Rank {local_rank}: Unexpected error at batch {batch_idx}")
            print(f"Error details: {traceback.format_exc()}")
            failed_indices.append(batch_idx)
            continue
    
    # Save final checkpoint
    with open(checkpoint_file, "w") as f:
        json.dump({
            "processed_indices": list(processed_indices),
            "failed_indices": failed_indices
        }, f)
    
    # Use barrier with explicit device
    if torch.cuda.is_available():
        dist.barrier(device_ids=[local_rank])
    else:
        dist.barrier()
    
    local_data = json_data
    gathered_data = [None] * world_size
    
    try:
        dist.all_gather_object(gathered_data, local_data)
    except Exception as e:
        print(f"Rank {local_rank}: Error during all_gather: {str(e)}")
        # Save local data as fallback
        with open(os.path.join(args.output_dir, f"videos2caption_rank{local_rank}.json"), "w") as f:
            json.dump(local_data, f, indent=4)
    
    if local_rank == 0:
        all_json_data = [item for sublist in gathered_data for item in sublist if sublist is not None]
        
        # Save failed indices
        if failed_indices:
            print(f"Failed to process {len(failed_indices)} items: {failed_indices[:10]}...")  # Show first 10
            with open(os.path.join(args.output_dir, "failed_indices.json"), "w") as f:
                json.dump(failed_indices, f, indent=4)
        
        with open(os.path.join(args.output_dir, "videos2caption.json"), "w") as f:
            json.dump(all_json_data, f, indent=4)
        
        print(f"Successfully processed {len(all_json_data)} items")
        print(f"Failed items: {len(failed_indices)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # dataset & dataloader
    parser.add_argument("--model_path", type=str, default="data/mochi")
    parser.add_argument("--model_type", type=str, default="mochi")
    # text encoder & vae & diffusion model
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=1,
        help="Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process.",
    )
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=1,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument("--text_encoder_name", type=str, default="google/t5-v1_1-xxl")
    parser.add_argument("--cache_dir", type=str, default="./cache_dir")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument("--vae_debug", action="store_true")
    parser.add_argument("--prompt_dir", type=str, default="./empty.txt")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    args = parser.parse_args()
    main(args)