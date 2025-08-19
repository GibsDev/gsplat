# Adaptive Sampling for High-Loss Images

This implementation adds adaptive sampling functionality to the Gaussian Splatting trainer, which biases training towards images with higher reconstruction loss while ensuring all images get at least one training iteration per epoch.

## Overview

The adaptive sampling system:

1. **Tracks per-image losses** with proper normalization for fair comparison between images
2. **Accounts for masks** by normalizing losses by valid pixel count
3. **Scales extra iterations** based on loss percentile ranking (0-10 extra iterations)
4. **Ensures fairness** by guaranteeing at least one sample per epoch for all images
5. **Provides statistics** for monitoring the sampling distribution

## Key Features

### Loss Normalization
- Losses are normalized by valid pixel count to ensure fair comparison
- Images with different mask coverage are compared appropriately
- Per-pixel loss metrics prevent bias towards larger images

### Percentile-Based Scaling
- Images are ranked by their average normalized loss
- Extra iterations scale based on percentile:
  - Bottom 50%: 0 extra iterations
  - 50-70%: 20% of max extra iterations
  - 70-80%: 40% of max extra iterations  
  - 80-90%: 70% of max extra iterations
  - Top 10%: Full max extra iterations

### Adaptive Weighting
- Sampling weights are updated every 5 epochs
- Weights reflect the number of extra iterations each image should receive
- Prevents too frequent dataloader recreation

## Configuration Options

```python
# Enable adaptive sampling
adaptive_sampling: bool = False

# Maximum additional iterations per epoch for high-loss images
max_extra_iterations: int = 10

# Loss history window size for computing moving averages
loss_history_window: int = 100

# Minimum loss difference to trigger additional sampling (relative to mean)
loss_threshold_factor: float = 1.2

# Enable verbose adaptive sampling logging
adaptive_sampling_verbose: bool = False
```

## Usage Examples

### Basic Usage
```bash
# Use the pre-configured adaptive sampling setup
python threshold_trainer.py adaptive

# Or enable adaptive sampling with custom parameters
python threshold_trainer.py default --adaptive_sampling --max_extra_iterations 5
```

### Custom Configuration
```bash
python threshold_trainer.py default \
  --adaptive_sampling \
  --max_extra_iterations 8 \
  --loss_history_window 50 \
  --adaptive_sampling_verbose
```

## Monitoring

### Tensorboard Metrics
The following metrics are logged to tensorboard under `adaptive_sampling/`:
- `total_extra_iterations`: Total extra iterations across all images
- `images_with_extra_sampling`: Number of images receiving extra iterations
- `avg_extra_per_image`: Average extra iterations per image (for those getting extra)
- `fraction_getting_extra`: Fraction of images receiving extra iterations

### Console Output
When `adaptive_sampling_verbose=True`, detailed statistics are printed every time the sampling weights are updated, including:
- Overall sampling statistics
- Top 10 images receiving the most extra iterations

### Progress Bar
The training progress bar shows adaptive sampling stats:
```
loss=0.045| sh degree=3| adaptive: 12/156 extra|
```

## Implementation Details

### AdaptiveSampler Class
The `AdaptiveSampler` class handles:
- Per-image loss tracking with normalization
- Percentile calculation for fair ranking
- Extra iteration scaling based on loss severity
- Sampling weight computation for PyTorch's WeightedRandomSampler

### Training Loop Integration
- Loss values and pixel counts are passed to the sampler after each training step
- Sampling weights are updated every 5 epochs to balance efficiency and responsiveness
- DataLoader is recreated with new weights when needed

### Mask Handling
- Valid pixel counts are computed from masks
- Losses are normalized by valid pixels for fair comparison
- Images with different mask coverage are ranked appropriately

## Benefits

1. **Improved Training Efficiency**: Focus training on difficult images that need more attention
2. **Better Convergence**: Problematic views get additional training iterations
3. **Fairness**: All images still get at least one iteration per epoch
4. **Mask Awareness**: Proper handling of masked regions in loss computation
5. **Scalable**: Extra iterations scale with loss magnitude, not binary threshold

## Considerations

- Slightly increases training time due to additional iterations on high-loss images
- May require tuning of `max_extra_iterations` based on dataset characteristics
- More complex than uniform sampling, but provides better results on challenging datasets
- Memory usage may increase slightly due to loss history tracking

## Future Improvements

- Adaptive adjustment of `max_extra_iterations` based on training progress
- Different scaling functions for extra iterations
- Integration with other training strategies (MCMC, etc.)
- Per-region adaptive sampling within images

