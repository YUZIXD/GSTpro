# GSTpro: robust graph representation learning across heterogeneous spatial omics platforms
 
## Overview

**GSTpro** is a graph representation learning framework for heterogeneous spatial omics data. GSTpro uses Delaunay Triangulation to construct platform-adaptive spatial graphs and integrates hybrid graph augmentation with multi-view contrastive learning to improve embedding robustness while preserving biologically relevant spatial relationships. These features can be applied to various down-stream tasks, including the delineation of anatomical and functional regions and the identification of anomalous tissue areas.

## Model Architecture

<div align="center">
  <img src="./assets/gstpro_framework.png" alt="GSTpro Architecture" width="800"/>
</div>

*Figure 1: GSTpro model architecture showing the hybrid-augmented multi-view contrastive learning framework. It consists of two key components: Hybrid Data Augmentation and Multi-view Contrastive Learning.*

## Installation

### Prerequisites

Make sure you have Python 3.7+ installed. The following packages are required:

- torch
- scanpy
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- scipy

### Install from Source

1. Clone the repository:
```bash
git clone https://github.com/YUZIXD/SGTpro
cd GSTpro
```

2. Install the package in development mode:
```bash
pip install -e ./gstpro
```

Alternatively, you can install the required dependencies manually:
```bash
pip install torch scanpy pandas numpy matplotlib seaborn scikit-learn scipy
```

## Usage

### Basic Usage

Run GSTpro using the main script with default parameters:

```bash
python -m scripts.main --dataset Dataset1 --model GSTpro --expe default
```

### Parameters

- `--dataset`: Dataset name (e.g., Dataset1, etc.)
- `--model`: Model name (default: GSTpro)
- `--expe`: Experiment configuration (default: default, or seed1, seed2, etc.)
