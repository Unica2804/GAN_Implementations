# GAN Playground (MNIST, FashionMNIST, CIFAR-10)

This repository contains multiple Generative Adversarial Network (GAN) notebook experiments plus a standalone inference script for conditional GAN checkpoints.

## What is in this repo

- Vanilla GAN on MNIST (fully connected baseline)
- DCGAN on MNIST (convolutional architecture)
- SNGAN-style setup on FashionMNIST (spectral normalization in discriminator)
- Conditional GAN on CIFAR-10 with projection discriminator and class-conditional generation
- Inference utility to generate or score images from saved cGAN checkpoints

## Project Structure

- `Notebooks/GAN.ipynb`: baseline MLP GAN for MNIST (28x28)
- `Notebooks/DCGAN.ipynb`: convolutional GAN for MNIST resized to 32x32
- `Notebooks/SNGAN.ipynb`: spectral-normalized discriminator experiment on FashionMNIST (32x32)
- `Notebooks/CGAN.ipynb`: class-conditional GAN on CIFAR-10 (projection discriminator)
- `inference.py`: command-line inference and scoring for cGAN checkpoints
- `checkpoints/`: trained weight files and checkpoint variants
- `generated_images/`: generated samples and inference outputs
- `data/`: downloaded dataset artifacts

## Requirements

Core dependencies are defined in `pyproject.toml`:

- Python >= 3.14
- torch
- torchvision
- matplotlib
- numpy

## Setup

### Option 1: pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install torch torchvision matplotlib numpy
```

### Option 2: uv (if you use pyproject workflow)

```bash
uv sync
```

## Notebook Guide

Open the `Notebooks/` folder and run cells top-to-bottom.

### 1) GAN.ipynb

- Dataset: MNIST
- Model: MLP generator + MLP discriminator
- Image size: 28x28 grayscale
- Loss: BCE
- Notes:
	- Uses one-sided label smoothing for real labels (0.9)
	- Saves epoch sample grids as `gan_epoch_<epoch>.png`

### 2) DCGAN.ipynb

- Dataset: MNIST resized to 32x32
- Model: ConvTranspose generator + Conv discriminator
- Image size: 32x32 grayscale
- Loss: BCE
- Notes:
	- Uses DCGAN-style initialization for Conv/BatchNorm layers
	- Saves generated grids to `generated_images/`

### 3) SNGAN.ipynb

- Dataset: FashionMNIST resized to 32x32
- Model: Conv generator + spectral-normalized discriminator
- Image size: 32x32 grayscale
- Loss: BCEWithLogits
- Notes:
	- Uses spectral normalization in discriminator layers
	- Includes small runtime optimizations (buffer reuse, non_blocking transfers)

### 4) CGAN.ipynb

- Dataset: CIFAR-10
- Model: class-conditional generator with Conditional BatchNorm + projection discriminator
- Image size: 32x32 RGB
- Loss: Hinge loss
- Notes:
	- Uses TTUR learning rates for G and D
	- Supports AMP and optional multi-GPU via DataParallel
	- Saves model weights to `checkpoints1/` in notebook execution context

## Inference Script (cGAN)

`inference.py` supports two modes:

1. `generate`: sample images by class label
2. `score`: score real/generated images with the projection discriminator

### Generate samples

```bash
python inference.py \
	--mode generate \
	--generator-ckpt checkpoints/ckpt3/checkpoints/cgan_generator.pth \
	--discriminator-ckpt checkpoints/ckpt3/checkpoints/cgan_discriminator.pth \
	--num-samples 10 \
	--labels 0,1,2,3,4,5,6,7,8,9 \
	--output generated_images/inference_grid_samples/cifar10_grid.png
```

### Generate and save individual images

```bash
python inference.py \
	--mode generate \
	--num-samples 8 \
	--labels 3 \
	--save-individual \
	--output generated_images/inference_grid_samples/class3_grid.png
```

### Score images with discriminator

```bash
python inference.py \
	--mode score \
	--input generated_images/inference_grid_samples \
	--labels 0 \
	--generator-ckpt checkpoints/ckpt3/checkpoints/cgan_generator.pth \
	--discriminator-ckpt checkpoints/ckpt3/checkpoints/cgan_discriminator.pth
```

## Checkpoints

Several checkpoint paths are present in this repo, including:

- `checkpoints/cgan_generator.pth`
- `checkpoints/cgan_discriminator.pth`
- `checkpoints/ckpt2/checkpoints1/`
- `checkpoints/ckpt3/checkpoints/`

If you use custom checkpoints, pass both generator and discriminator paths explicitly to `inference.py`.

## Practical Tips

- Use GPU for faster training (`cuda` if available).
- If notebook workers cause issues, reduce `num_workers` to 0-2.
- For stable GAN training, keep an eye on generated samples each epoch, not only losses.
- Keep dataset normalization and output activation (`tanh`) consistent.

## Next Improvements (optional)

- Add reusable model modules outside notebooks (`models/`, `train/`, `utils/`)
- Add reproducible training scripts and config files
- Log metrics/images with TensorBoard or Weights & Biases
- Add FID/IS evaluation pipeline
