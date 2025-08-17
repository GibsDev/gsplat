python examples/simple_trainer.py default --data-dir /workspace/home/Documents/insv-extractor/output/Rocca-0724/colmap --data-factor 1 --result-dir results/Rocca-0724-test --save-ply --disable-video --visible-adam --test-every 1 --random-bkgd

python examples/threshold_trainer.py default --data-dir /workspace/home/Documents/insv-extractor/output/Rocca-0724/colmap --result-dir results/Rocca-0724-test2


# Run 14

Found a good value for the global scale around 0.2

# Run 15

Try enabling other optimization params

scales_lr: float = 5e-3
->
scales_lr: float = 5e-4

Not beneficial. Made the splat more sparse

reverted

# Run 16

opacity_reg from 0.01 -> 0.001

This seems to create less mess outside of the internal surfaces of the splat

Going to keep this

# Run 16.5

sh_degree_interval from 1000 -> 20000

Didn't seem to have an impact

reverted

# Run 17

ssim_lambda from 0.2 to 0.5

Definitely making a very positive difference

# Run 18

ssim_lambda from 0.5 to 1.0

Splat count got very high during training and slowed the training speed down quite a bit

final count was around 8 million splats (1.9GB)

Going to continue with 0.5 for other experiments.

# Backlog

Can we try to translate these parameters over to GSPL so we can use gsplat with masking?
Is there any way to cap the number of splats with the default trainer (gsplat)?
Mess with init scale?

# Q and A

## What happens if we change ssim ratio in gaussian-splatting-cuda trainer?

It does seem to add a bit more detail into the scene, but the light from the outside windows seem to be blown out quite a bit. The gs-cuda repo seems to do a much better job at recreatign behind the bar and peeking into the kitchen area.

