#!/usr/bin/env python3
"""
Simple LoRA inference script with hardcoded paths.
Just run: python simple_lora_inference.py
"""

import torch
import time
import sys
from PIL import Image
from pathlib import Path
from diffusers import FluxFillPipeline
import warnings
import numpy as np
warnings.filterwarnings("ignore", category=FutureWarning)

# HARDCODED CONFIGURATION
BASE_MODEL = "black-forest-labs/FLUX.1-Fill-dev"
LORA_PATH = "sketch/checkpoint-9000"
INPUT_DIR = "."  # Current directory
OUTPUT_DIR = "opp"
IMAGES_FOLDER = "amature-insta"  # Folder containing 1.png, 2.png, etc.
MASKS_FOLDER = "masks"    # Folder containing image_001.png, image_002.png, etc.

# Generation parameters
PROMPT = "Two-panel image showcase a photo and its simplified black and white gesture drawing; [IMAGE1] photo. [IMAGE2] minimal gesture drawing"
NUM_INFERENCE_STEPS = 28
GUIDANCE_SCALE = 30
SEED = 567567
WIDTH = 1536
HEIGHT = 1184

# Processing parameters
START_FROM = 1  # Start from image 1.png
MAX_IMAGES = 100
RESUME = True  # Skip already processed images

def print_progress(message):
    """Print progress message with timestamp"""
    current_time = time.strftime("%H:%M:%S")
    print(f"[{current_time}] {message}")
    sys.stdout.flush()

def find_corresponding_mask(masks_dir: Path, image_number: int):
    """Find a mask file that corresponds to the given image number."""
    patterns = [
        f"image_{image_number:03d}.png",  # image_001.png, image_002.png, etc.
        f"image_{image_number:03d}.jpg",
        f"mask_{image_number:03d}.png",
        f"{image_number:03d}.png",
        f"{image_number}.png",
    ]
    
    for pattern in patterns:
        mask_path = masks_dir / pattern
        if mask_path.exists():
            return mask_path
    
    return None

def find_image_mask_pairs():
    """Find all image-mask pairs"""
    input_path = Path(INPUT_DIR)
    images_dir = input_path / IMAGES_FOLDER
    masks_dir = input_path / MASKS_FOLDER
    
    print_progress(f"Looking for images in: {images_dir}")
    print_progress(f"Looking for masks in: {masks_dir}")
    
    if not images_dir.exists():
        raise ValueError(f"Images directory not found: {images_dir}")
    if not masks_dir.exists():
        raise ValueError(f"Masks directory not found: {masks_dir}")
    
    # Find all image files
    image_files = []
    for ext in ['.png', '.jpg', '.jpeg']:
        image_files.extend(images_dir.glob(f"*{ext}"))
    
    # Sort by number
    def get_number(path):
        try:
            return int(path.stem)
        except ValueError:
            return 0
    
    image_files.sort(key=get_number)
    print_progress(f"Found {len(image_files)} images")
    
    # Match with masks
    pairs = []
    for img_path in image_files:
        try:
            img_number = int(img_path.stem)
        except ValueError:
            continue
        
        if img_number < START_FROM:
            continue
        
        mask_path = find_corresponding_mask(masks_dir, img_number)
        if mask_path:
            pairs.append((img_path, mask_path))
            print_progress(f"Found pair: {img_path.name} ↔ {mask_path.name}")
        else:
            print_progress(f"Warning: No mask found for {img_path.name}")
        
        if len(pairs) >= MAX_IMAGES:
            break
    
    return pairs

def load_pipeline():
    """Load pipeline with LoRA"""
    print_progress("Loading base model...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load base pipeline
    pipe = FluxFillPipeline.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        use_safetensors=True
    )
    
    # Load LoRA
    lora_path = Path(LORA_PATH)
    if not lora_path.exists():
        raise ValueError(f"LoRA path not found: {lora_path}")
    
    print_progress(f"Loading LoRA from: {lora_path}")
    pipe.load_lora_weights(str(lora_path))
    
    # Move to device
    pipe = pipe.to(device)
    
    try:
        pipe.enable_attention_slicing()
        print_progress("Attention slicing enabled")
    except:
        pass
    
    return pipe, device

def process_image(pipe, img_path, mask_path, generator, output_dir):
    """Process a single image"""
    # Load images
    input_image = Image.open(img_path).convert("RGB")
    mask_image = Image.open(mask_path).convert("L")
    
    # Resize if needed
    if input_image.size != (WIDTH, HEIGHT):
        input_image = input_image.resize((WIDTH, HEIGHT), Image.LANCZOS)
    if mask_image.size != (WIDTH, HEIGHT):
        mask_image = mask_image.resize((WIDTH, HEIGHT), Image.LANCZOS)
    
    # Check mask
    mask_array = np.array(mask_image)
    print_progress(f"    Mask stats - Min: {mask_array.min()}, Max: {mask_array.max()}")
    
    # Generate
    with torch.no_grad():
        torch.cuda.empty_cache()
        input_image.save("image.jpg")
        mask_image.save("mask.jpg")
        result = pipe(
            prompt=PROMPT,
            image=input_image,
            mask_image=mask_image,
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            generator=generator,
            output_type="pil",
        )
        output_image = result.images[0]
    
    # Save results
    base_name = img_path.stem
    input_image.save(output_dir / f"{base_name}_input.png")
    output_image.save(output_dir / f"{base_name}_output.png")
    mask_image.save(output_dir / f"{base_name}_mask.png")
    
    return output_dir / f"{base_name}_output.png"

def main():
    print("=" * 60)
    print("SIMPLE LORA INFERENCE SCRIPT")
    print("=" * 60)
    print(f"Base Model: {BASE_MODEL}")
    print(f"LoRA Path: {LORA_PATH}")
    print(f"Input Dir: {INPUT_DIR}")
    print(f"Output Dir: {OUTPUT_DIR}")
    print(f"Resolution: {WIDTH}x{HEIGHT}")
    print(f"Starting from image: {START_FROM}")
    print("=" * 60)
    
    # Create output directory
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True)
    
    # Find image pairs
    print_progress("Finding image-mask pairs...")
    try:
        pairs = find_image_mask_pairs()
    except Exception as e:
        print_progress(f"ERROR: {e}")
        return
    
    if not pairs:
        print_progress("No image-mask pairs found!")
        return
    
    print_progress(f"Found {len(pairs)} pairs to process")
    
    # Load pipeline
    print_progress("Loading pipeline...")
    try:
        pipe, device = load_pipeline()
        print_progress("Pipeline loaded successfully")
    except Exception as e:
        print_progress(f"ERROR loading pipeline: {e}")
        return
    
    # Setup generator
    generator = torch.Generator(device=device).manual_seed(SEED)
    
    # Process images
    print_progress("Starting processing...")
    total_start = time.time()
    processed = 0
    failed = 0
    
    for i, (img_path, mask_path) in enumerate(pairs, 1):
        try:
            img_number = int(img_path.stem)
            output_path = output_dir / f"{img_path.stem}_output.png"
            
            # Skip if already exists and resume is enabled
            if RESUME and output_path.exists():
                print_progress(f"[{img_number}] Skipping {img_path.name} (already exists)")
                processed += 1
                continue
            
            print_progress(f"[{img_number}] Processing {img_path.name}...")
            start_time = time.time()
            
            result_path = process_image(pipe, img_path, mask_path, generator, output_dir)
            
            process_time = time.time() - start_time
            processed += 1
            
            print_progress(f"    ✓ Completed in {process_time:.1f}s")
            
            # ETA calculation
            if processed > 0:
                avg_time = (time.time() - total_start) / processed
                remaining = len(pairs) - i
                eta_minutes = (remaining * avg_time) / 60
                print_progress(f"    ETA: {eta_minutes:.1f} minutes ({remaining} remaining)")
                
        except Exception as e:
            failed += 1
            print_progress(f"    ✗ FAILED: {e}")
            # Log error
            with open(output_dir / "errors.txt", "a") as f:
                f.write(f"{img_path.name}: {str(e)}\n")
    
    total_time = time.time() - total_start
    print("\n" + "=" * 60)
    print("PROCESSING COMPLETED")
    print("=" * 60)
    print_progress(f"Processed: {processed} images")
    print_progress(f"Failed: {failed} images")
    print_progress(f"Total time: {total_time/60:.1f} minutes")
    print_progress(f"Average: {total_time/max(1,processed):.1f} seconds per image")
    print_progress(f"Results saved to: {output_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()