# Notebooks Guide

This folder contains four GAN experiments organized from baseline to more advanced setups.

## Notebooks Overview

## 1) GAN.ipynb

- Dataset: MNIST
- Architecture: Fully connected Generator and Discriminator
- Input image size: 28x28 grayscale
- Key idea: Simple baseline GAN with label smoothing and epoch-wise sample saving

## 2) DCGAN.ipynb

- Dataset: MNIST resized to 32x32
- Architecture: Convolutional DCGAN (ConvTranspose Generator + Conv Discriminator)
- Input image size: 32x32 grayscale
- Key idea: Better image quality than MLP GAN through convolutional inductive bias

## 3) SNGAN.ipynb

- Dataset: FashionMNIST resized to 32x32
- Architecture: Conv Generator + Spectral Normalization in the Discriminator
- Input image size: 32x32 grayscale
- Key idea: Improved discriminator stability with spectral norm

## 4) CGAN.ipynb

- Dataset: CIFAR-10
- Architecture: Conditional Generator with Conditional BatchNorm + Projection Discriminator
- Input image size: 32x32 RGB
- Key idea: Class-controlled image generation and stronger conditional training setup

## Recommended Run Order

1. GAN.ipynb
2. DCGAN.ipynb
3. SNGAN.ipynb
4. CGAN.ipynb

This order helps you move from the simplest GAN concepts to conditional, projection-based models.

## Common Runtime Notes

- Use a GPU if available for practical training speed.
- If DataLoader workers cause issues on your machine, reduce num_workers.
- Run cells in order to avoid missing variables/checkpoints.
- Watch generated samples after each epoch; losses alone are not enough to judge quality.

## Outputs and Checkpoints

- Some notebooks save generated image grids each epoch.
- CGAN notebook saves model weights in a checkpoints folder created in the notebook run directory.
- The root project includes checkpoint variants under checkpoints/ and can be used with inference.py.
