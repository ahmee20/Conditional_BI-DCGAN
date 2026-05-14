# Conditional BI-DCGAN on CIFAR-10

This project extends Bayesian Inference Deep Convolutional GANs (BI-DCGAN) from unconditional image generation to class-conditioned image generation on CIFAR-10. The notebook compares a conditional BI-DCGAN against a regular Conditional GAN (CGAN) baseline and evaluates both models with qualitative and quantitative metrics.

## Project Overview

The main notebook:

- builds a conditional BI-DCGAN with Bayesian convolutional layers
- builds a regular CGAN baseline for comparison
- trains both models on CIFAR-10
- evaluates generation diversity using covariance eigenvalues
- evaluates class conditioning with a classifier-based accuracy test
- visualizes generated samples and confusion matrices

## Files

- `conditional-BI-DCGAN.ipynb`: main project notebook
- `conditional_bi_dcgan.pdf`: project report / exported documentation

## Dataset and Preprocessing

The project uses the CIFAR-10 dataset and preprocesses it as follows:

- converts RGB images to grayscale
- resizes images to `64 x 64`
- normalizes images to the `[-1, 1]` range
- applies random horizontal flip
- adds Gaussian noise during GAN training

## Model Setup

### Conditional BI-DCGAN

The Bayesian model injects class labels into both the generator and discriminator. It uses Bayesian convolutional layers so weights are sampled from learned posterior distributions during training.

### CGAN Baseline

The baseline model uses deterministic convolutional layers with the same conditional generation setup, allowing a direct comparison against the Bayesian variant.

## Configuration

Key notebook settings:

- dataset: `CIFAR-10`
- image size: `64`
- channels: `1`
- classes: `10`
- latent dimension: `128`
- batch size: `64`
- epochs: `20`
- learning rate: `2e-4`
- Adam betas: `(0.5, 0.999)`
- BI-DCGAN KL weight: `1e-5`
- classifier evaluation epochs: `8`

## Results Summary

The notebook reports the following final summary metrics:

- Conditional BI-DCGAN final generator loss: `1.039444`
- Conditional BI-DCGAN final discriminator loss: `1.449963`
- CGAN final generator loss: `2.169499`
- CGAN final discriminator loss: `0.807252`
- Conditional BI-DCGAN top eigenvalue: `316.773207`
- Conditional BI-DCGAN conditional accuracy: `48.4%`
- CGAN conditional accuracy: `39.2%`
- Conditional BI-DCGAN explicit test accuracy: `47.7%`

These results suggest the conditional BI-DCGAN improves class-conditional generation quality and diversity over the regular CGAN baseline in this experiment.

## Requirements

The notebook installs or uses:

- `torch`
- `torchvision`
- `numpy`
- `matplotlib`

## How to Run

1. Open `conditional-BI-DCGAN.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.
2. Install the required Python packages if they are not already available.
3. Run the notebook cells in order.
4. The notebook will download CIFAR-10 automatically into `./data`.

## Suggested Repository Description

`Conditional BI-DCGAN on CIFAR-10 with Bayesian convolutional layers, CGAN baseline comparison, and diversity plus conditional accuracy evaluation.`
