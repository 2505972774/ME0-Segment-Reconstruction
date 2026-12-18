# ME0SegReco

ME0 Segment Reconstruction using Deep Learning

## Overview

ME0SegReco is a deep learning framework for ME0 (Muon Endcap 0) segment reconstruction in particle physics experiments. This project provides implementations of multiple neural network architectures (CNN and Transformer) for hit-level segment reconstruction tasks, built on PyTorch Lightning.

## Features

- **Multiple Model Architectures**:
  - 3D Convolutional Neural Network (ME0SegCNN3d)
  - Transformer Encoder-based model (ME0Transformer)
- **PyTorch Lightning Integration**: Simplified training, validation, and testing workflows
- **Flexible Configuration**: YAML-based configuration system using jsonargparse
- **Comprehensive Metrics**: Hit-level, segment-level
- **Data Processing**: HDF5-based dataset handling with efficient batching
- **Post-processing**: Clustering algorithms for segment reconstruction

## Installation

### Prerequisites

- [Micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) or Conda
- CUDA-capable GPU (recommended)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/YeonZooo/ME0SegReco.git
cd ME0SegReco
```

2. Create and activate the conda environment:
```bash
micromamba env create -f environment.yaml
micromamba activate ME0SegReco-py311
```

> **Note**: The `environment.yaml` file is configured for the University of Seoul GPU cluster. Users must modify dependency versions (e.g., PyTorch, CUDA) to ensure compatibility with their local environments.

3. Set up the Python path:
```bash
source setup.sh
```

## Usage

### Jupyter Notebooks

Explore the project through the example notebooks in the `examples/` directory:
- `00.dataset.ipynb`: Dataset exploration and visualization
- `01.ME0SegCNN3d.ipynb`: CNN model examples
- `02.ME0Transformer.ipynb`: Transformer model examples
- `03.Metrics.ipynb`: Metrics computation and analysis

## Project Structure

```
ME0SegReco/
├── config/                 # Configuration files
│   ├── cnn.yaml
│   └── transformer.yaml
├── data/                   # Data directory (HDF5 files)
├── examples/               # Jupyter notebooks
├── src/me0/               # Source code
│   ├── data/              # Dataset implementations
│   ├── lightning/         # PyTorch Lightning modules
│   ├── losses.py          # Loss functions
│   ├── metrics/           # Evaluation metrics
│   ├── modules/           # Model architectures
│   │   ├── cnn/          # CNN models
│   │   └── transformer/  # Transformer models
│   ├── postprocessing/    # Clustering and post-processing
│   └── utils/             # Utility functions
├── train.py               # Main training script
├── environment.yaml       # Conda environment specification
└── README.md             # This file
```

## Model Architectures

### 3D CNN (ME0SegCNN3d)
- Processes 3D spatial representations of detector hits
- Multiple convolutional layers with batch normalization
- Configurable channel dimensions and kernel sizes
- GELU activation functions

### Transformer (ME0Transformer)
- Transformer encoder architecture for sequence modeling
- Multi-head self-attention mechanism
- Configurable number of layers, attention heads, and feedforward dimensions
- Supports input padding masks for variable-length sequences

## Metrics

The framework provides comprehensive evaluation metrics:
- **Hit-level metrics**: Precision, recall, F1-score for individual hits
- **Segment-level metrics**: Segment reconstruction quality
- **Segment metrics for graphs**: torchmetrics to create performance graphs

## Dataset Generation

To generate datasets for training and evaluation, use the dataset generation code available at:
https://gitlab.cern.ch/yeonju/me0segreco

The repository includes comprehensive documentation for dataset generation. Please refer to its README for detailed instructions.

## Data Format

The project uses HDF5 format for data storage. Input data is expected to have:
- Hit positions and features
- Ground truth segment labels
- Event-level metadata

## Development

### Environment
- Python 3.11
- PyTorch 2.6.0
- PyTorch Lightning 2.5.1
- PyTorch Geometric 2.6.1

### Key Dependencies
- `h5py`: HDF5 data handling
- `tensordict`: Efficient tensor manipulation
- `einops`: Tensor operations
- `mplhep`: HEP-style plotting
- `scienceplots`: Scientific publication-quality plots

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Contact

For questions or issues, please open an issue on the GitHub repository.
