# Mask Application Only in Loss Function

This document explains the modifications made to apply masks only during loss calculation, not to the rendered output.

## Overview

Previously, masks were applied directly to the rendered output in the `rasterize_splats` method, setting masked pixels to black. This approach had the downside that the full scene wasn't rendered, which could affect:

- Visual debugging and inspection
- Viewer functionality
- Evaluation metrics
- Video generation

The new implementation applies masks **only during loss calculation**, allowing the full scene to be rendered while ensuring that only unmasked pixels contribute to the training loss.

## Changes Made

### 1. Modified `rasterize_splats` Method

**Before:**
```python
def rasterize_splats(self, ..., masks=None, ...):
    # ... rasterization code ...
    if masks is not None:
        render_colors[~masks] = 0  # Set masked pixels to black
    return render_colors, render_alphas, info
```

**After:**
```python
def rasterize_splats(self, ..., **kwargs):
    # ... rasterization code ...
    # No mask application - return full rendered image
    return render_colors, render_alphas, info
```

### 2. Modified Loss Calculation in Training Loop

**Before:**
```python
# loss
l1loss = F.l1_loss(colors, pixels)
ssimloss = 1.0 - fused_ssim(
    colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), padding="valid"
)
loss = l1loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda
```

**After:**
```python
# loss
if masks is not None:
    # Apply masks only during loss calculation, not to rendered output
    masked_colors = colors[masks]  # [N_valid, 3] where N_valid is number of valid pixels
    masked_pixels = pixels[masks]  # [N_valid, 3]
    l1loss = F.l1_loss(masked_colors, masked_pixels)
    
    # For SSIM, we need to keep spatial structure, so we zero out masked regions
    # but only for loss computation
    colors_for_ssim = colors.clone()
    pixels_for_ssim = pixels.clone()
    colors_for_ssim[~masks] = 0
    pixels_for_ssim[~masks] = 0
    ssimloss = 1.0 - fused_ssim(
        colors_for_ssim.permute(0, 3, 1, 2), pixels_for_ssim.permute(0, 3, 1, 2), padding="valid"
    )
else:
    # No masks, compute loss normally
    l1loss = F.l1_loss(colors, pixels)
    ssimloss = 1.0 - fused_ssim(
        colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), padding="valid"
    )
loss = l1loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda
```

### 3. Updated Evaluation Metrics

**Before:**
```python
metrics["psnr"].append(self.psnr(colors_p, pixels_p))
metrics["ssim"].append(self.ssim(colors_p, pixels_p))
metrics["lpips"].append(self.lpips(colors_p, pixels_p))
```

**After:**
```python
# Apply masks to evaluation metrics if available
if masks is not None:
    # For pixel-wise metrics, only evaluate on valid pixels
    masked_colors_p = colors_p[:, :, masks[0]]  # [1, 3, N_valid]
    masked_pixels_p = pixels_p[:, :, masks[0]]  # [1, 3, N_valid]
    
    # Compute PSNR on valid pixels only
    if masked_colors_p.numel() > 0:
        mse = torch.mean((masked_colors_p - masked_pixels_p) ** 2)
        psnr_val = 10 * torch.log10(1.0 / (mse + 1e-8))
        metrics["psnr"].append(psnr_val)
    else:
        metrics["psnr"].append(self.psnr(colors_p, pixels_p))
    
    # For SSIM and LPIPS, zero out masked regions but keep spatial structure
    colors_p_masked = colors_p.clone()
    pixels_p_masked = pixels_p.clone()
    colors_p_masked[:, :, ~masks[0]] = 0
    pixels_p_masked[:, :, ~masks[0]] = 0
    
    metrics["ssim"].append(self.ssim(colors_p_masked, pixels_p_masked))
    metrics["lpips"].append(self.lpips(colors_p_masked, pixels_p_masked))
else:
    # No masks, compute metrics normally
    metrics["psnr"].append(self.psnr(colors_p, pixels_p))
    metrics["ssim"].append(self.ssim(colors_p, pixels_p))
    metrics["lpips"].append(self.lpips(colors_p, pixels_p))
```

### 4. Removed Mask Parameters from Rasterization Calls

Updated all calls to `rasterize_splats` to remove the `masks=masks` parameter since masks are no longer applied during rasterization.

## Benefits

### 1. Full Scene Rendering
- The complete scene is always rendered, regardless of masks
- Better for visual debugging and inspection
- Viewer shows the full rendered scene

### 2. Consistent Training
- Only unmasked pixels contribute to the loss
- Training focuses on valid regions while preserving full scene context
- Gradients are computed only for pixels that should be optimized

### 3. Better Evaluation
- Metrics are computed only on valid (unmasked) regions
- More accurate assessment of reconstruction quality
- Consistent evaluation between masked and unmasked datasets

### 4. Preserved Functionality
- Video generation shows full scenes
- Trajectory rendering works normally
- All viewer features remain functional

## Usage

The usage remains exactly the same from a user perspective:

1. **Dataset Setup**: Place mask files in the `masks/` directory following the naming convention
2. **Training**: Run training normally - masks are automatically detected and applied to loss calculation only
3. **Evaluation**: Metrics are computed on valid regions only when masks are present

## Testing

Use the provided test script to verify the implementation:

```bash
python examples/test_mask_loss_only.py
```

This test verifies that:
- Masks are correctly applied to L1 and SSIM loss calculations
- Rendered output remains unchanged (full scene preserved)
- Evaluation metrics handle masks properly
- Mask indexing works correctly

## Implementation Details

### L1 Loss with Masks
```python
# Extract only valid pixels for L1 loss
masked_colors = colors[masks]  # Shape: [N_valid, 3]
masked_pixels = pixels[masks]  # Shape: [N_valid, 3]
l1loss = F.l1_loss(masked_colors, masked_pixels)
```

### SSIM Loss with Masks
```python
# Zero out masked regions but preserve spatial structure
colors_for_ssim = colors.clone()
pixels_for_ssim = pixels.clone()
colors_for_ssim[~masks] = 0
pixels_for_ssim[~masks] = 0
ssimloss = 1.0 - fused_ssim(
    colors_for_ssim.permute(0, 3, 1, 2), 
    pixels_for_ssim.permute(0, 3, 1, 2), 
    padding="valid"
)
```

### PSNR Evaluation with Masks
```python
# Compute PSNR only on valid pixels
masked_colors_p = colors_p[:, :, masks[0]]
masked_pixels_p = pixels_p[:, :, masks[0]]
mse = torch.mean((masked_colors_p - masked_pixels_p) ** 2)
psnr_val = 10 * torch.log10(1.0 / (mse + 1e-8))
```

## Backward Compatibility

This implementation is fully backward compatible:
- Datasets without masks work exactly as before
- Existing training configurations require no changes
- All command-line options remain the same

## Depth Loss Handling

Depth loss is computed on sparse 3D points projected to the image plane, not on full image pixels. Since masks typically exclude certain image regions from RGB supervision, depth loss is left unchanged as it operates on a different data modality (3D structure vs. 2D appearance).
