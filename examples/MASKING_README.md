# COLMAP Dataset Masking Support

This document explains how to use masking with COLMAP datasets in the gsplat trainer.

## Overview

The masking functionality allows you to specify per-image masks that indicate which pixels should be used during training and evaluation. This is useful for:

- Removing unwanted objects or regions from training
- Handling dynamic objects in static scene reconstruction
- Masking out sky regions or other problematic areas
- Creating custom training regions

## Directory Structure

For a COLMAP dataset with masking support, your directory structure should look like this:

```
your_dataset/
├── images/           # Original images
│   ├── image1.jpg
│   ├── subdir/
│   │   └── image2.jpg
│   └── ...
├── masks/            # Mask images (sibling to images/)
│   ├── image1.jpg.png
│   ├── subdir/
│   │   └── image2.jpg.png
│   └── ...
├── sparse/           # COLMAP reconstruction
│   └── 0/
│       ├── cameras.bin
│       ├── images.bin
│       └── points3D.bin
└── ...
```

## Mask File Format

### Naming Convention
For each image, the corresponding mask must follow this naming pattern:
- **Image**: `images/path/to/image.jpg`  
- **Mask**: `masks/path/to/image.jpg.png`

The mask file name is the image file name with `.png` appended.

### File Format
- **Format**: PNG images (grayscale or RGB)
- **Values**: 
  - `255` (white) or non-zero values = **valid/visible pixels** (will be used in training)
  - `0` (black) = **masked/invalid pixels** (will be ignored in training)
- **Size**: Should match the corresponding image dimensions

## Usage

### 1. Basic Usage

Simply place your mask files in the `masks/` directory following the naming convention. The trainer will automatically detect and load them:

```bash
# Train with masks (automatically detected)
python examples/simple_trainer.py default --data_dir /path/to/your/dataset
```

### 2. Creating Example Masks

Use the provided script to create example masks for testing:

```bash
# Create circular masks in the center of each image
python examples/create_example_masks.py /path/to/dataset --mask_type center_circle

# Create border masks (mask out edges)
python examples/create_example_masks.py /path/to/dataset --mask_type border

# Create checkerboard pattern masks
python examples/create_example_masks.py /path/to/dataset --mask_type checkerboard
```

### 3. Testing Mask Loading

Test that your masks are loaded correctly:

```bash
python examples/test_masking.py --data_dir /path/to/dataset --factor 1
```

This will show:
- Whether masks are detected
- How many masks are available
- Sample mask statistics (dimensions, valid pixel ratio, etc.)

## Features

### Automatic Resizing
- Masks are automatically resized to match image dimensions if they don't match
- Uses nearest-neighbor interpolation to preserve binary nature

### Downsampling Support
- Works with downsampled images (factor > 1)
- Masks are resized accordingly

### Distortion Handling
- For cameras with distortion parameters, masks are automatically undistorted
- Combines with camera undistortion masks when needed

### Patch Cropping
- During training with `patch_size`, masks are cropped to match image patches
- Maintains spatial correspondence

### Training Integration
- Masked pixels are automatically excluded from loss computation
- Works with all loss types (L1, SSIM, depth loss, etc.)

## Implementation Details

### Parser Class Changes
- Added `mask_paths` attribute to store per-image mask file paths
- Automatic detection of `masks/` directory
- Graceful handling when masks are missing

### Dataset Class Changes
- Loads masks per-image instead of per-camera
- Handles mask undistortion for distorted cameras
- Applies masks during patch cropping
- Returns masks in dataset items when available

### Trainer Integration
The existing trainer code already handles masks correctly:
```python
# In rasterize_splats method, masks are applied:
if masks is not None:
    render_colors[~masks] = 0
```

## Troubleshooting

### Common Issues

1. **Masks not detected**
   - Ensure `masks/` directory exists as sibling to `images/`
   - Check file naming: `image.jpg` → `image.jpg.png`
   - Verify file permissions

2. **Dimension mismatch**
   - Masks are automatically resized, but check original dimensions
   - Ensure masks correspond to correct images

3. **No effect during training**
   - Verify mask values: use 255 for valid pixels, 0 for invalid
   - Check that masks have valid pixels (not all black)

### Debug Information

The parser provides debug output:
```
[Parser] Found mask directory: /path/to/masks
[Parser] Warning: Mask not found for image.jpg at /path/to/masks/image.jpg.png
```

Enable debug output in the test script to see detailed mask loading information.

## Examples

### Creating Custom Masks

```python
import numpy as np
import imageio

# Load original image
image = imageio.imread('image.jpg')
height, width = image.shape[:2]

# Create custom mask (example: mask out top 20% of image)
mask = np.ones((height, width), dtype=np.uint8) * 255
mask[:int(height * 0.2), :] = 0  # Top 20% masked out

# Save mask
imageio.imwrite('masks/image.jpg.png', mask)
```

### Batch Processing

```python
import os
import imageio
import numpy as np

def create_masks_for_directory(images_dir, masks_dir, mask_function):
    os.makedirs(masks_dir, exist_ok=True)
    
    for root, dirs, files in os.walk(images_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.png')):
                image_path = os.path.join(root, file)
                rel_path = os.path.relpath(image_path, images_dir)
                
                # Load image
                image = imageio.imread(image_path)
                
                # Create mask using custom function
                mask = mask_function(image)
                
                # Save mask
                mask_path = os.path.join(masks_dir, rel_path + '.png')
                os.makedirs(os.path.dirname(mask_path), exist_ok=True)
                imageio.imwrite(mask_path, mask)

# Example usage
def my_mask_function(image):
    # Custom masking logic
    height, width = image.shape[:2]
    mask = np.ones((height, width), dtype=np.uint8) * 255
    # Add your masking logic here
    return mask

create_masks_for_directory('images/', 'masks/', my_mask_function)
```
