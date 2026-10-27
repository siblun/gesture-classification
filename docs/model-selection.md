# Model Architecture Selection

## Selected Architecture

**EfficientNet-B0** with pretrained ImageNet weights.

## Rationale

- EfficientNet-B0 is one of the architectures permitted by the project requirements.
- Pretrained weights provide useful visual features and reduce the need to learn all features from scratch on a dataset of 5,000 images.
- The model provides a practical balance between model complexity and computational cost.
- Apple Silicon hardware acceleration can be used during training when supported by the installed PyTorch environment.

## Input Configuration

- Input channels: 3 (RGB)
- Input size: 224 × 224 pixels
- Number of output classes: 10
- Pretrained weights: ImageNet

The input size follows the standard Torchvision preprocessing for EfficientNet-B0. Before training, the preprocessing pipeline should be checked to ensure that hands are not cropped.

## Dataset Classes

`call`, `dislike`, `fist`, `four`, `like`, `ok`, `one`, `palm`, `peace`, `stop`.

## Future Evaluation

The selected architecture will be evaluated on the validation set. Test data will be reserved for final evaluation after model selection.
