![restricted_boltzmann](https://raw.githubusercontent.com/jzsmoreno/restricted_boltzmann/main/restricted_boltzmann.png)

![GitHub last commit](https://img.shields.io/github/last-commit/jzsmoreno/restricted_boltzmann?style=for-the-badge)
![GitHub repo size](https://img.shields.io/github/repo-size/jzsmoreno/restricted_boltzmann?style=for-the-badge)
![License](https://img.shields.io/github/license/jzsmoreno/restricted_boltzmann?style=for-the-badge)
[![CI - Test](https://github.com/jzsmoreno/restricted_boltzmann/actions/workflows/code-quality.yml/badge.svg)](https://github.com/jzsmoreno/restricted_boltzmann/actions/workflows/code-quality.yml)


# restricted_boltzmann
Package for the implementation of restricted Boltzmann machines 

## Installation

This package can be easily installed with pip:
```bash
pip install git+https://github.com/jzsmoreno/restricted_boltzmann
```

## Features

- **Training**: Implements Contrastive Divergence (CD) and other training algorithms for RBMs.
- **Inference**: Support for both Gibbs sampling and deterministic inference methods.
- **Customization**: Allows the configuration of various hyperparameters such as the number of hidden units, learning rate, and batch size.
- **Genetic hyperparameter search**: `train_genetic()` evolves populations of RBMs with mutation, crossover and diversity regularization to find good architectures automatically.
- **Sampling & inference**: Gibbs sampling (`sample()`), reconstruction (`reconstruct()`) and hidden representations (`transform()`).
- **Visualization**: `RBMReportGenerator` builds a self-contained HTML report with animated GIFs of the learned model.
- **Compatibility**: Can be easily integrated with popular deep learning frameworks like TensorFlow or PyTorch for more advanced use cases.

## Interactive HTML Report & Visualizations

The package includes `RBMReportGenerator`, which produces a self-contained HTML
report with interactive heatmaps, summary statistics, auto-generated key
insights and animated GIFs of the model's learned behavior (generated on the
MNIST example, 392 hidden units):

**Gibbs sampling** the visible layer evolves from a random state toward
patterns typical of the trained model, one alternating Gibbs step per frame:

![Gibbs sampling](docs/images/gibbs_sampling.gif)

**How hidden units are activated** each hidden unit's learned weight template
and its mean activation across the dataset:

![Hidden unit activation flow](docs/images/activation_flow.gif)

**Latent space traversal** the reconstruction morphs from one sample to
another through the learned latent space:

![Latent traversal](docs/images/latent_traversal.gif)

Generate it yourself:

```python
from restricted_boltzmann.tools import RBMReportGenerator

activations = model.get_hidden_activations(x_test)
reporter = RBMReportGenerator(folder_path="reports")
reporter.generate(
    activations,
    x_test,
    num_samples=8,
    reconstructed_data=model.reconstruct(x_test),
    weights=model.W.numpy(),
    visible_bias=model.vb.numpy(),
    hidden_bias=model.hb.numpy(),
)
```

## Applications

RBMs are widely used in various real-world applications, including:

- **Pattern Recognition**: Feature extraction in pattern recognition problems, such as handwriting recognition or pattern classification.
- **Recommendation Systems**: Collaborative filtering for recommending products, movies, or other items based on user behavior (e.g., movie or book recommendations).
- **Radar Target Recognition**: Used in radar systems to detect low signal-to-noise ratio (SNR) targets in environments with high noise levels.

## Key Features of RBMs

- **Unsupervised Learning**: RBMs learn from input data without requiring labeled responses.
- **Recurrent and Symmetric Structure**: The network structure is symmetric, with the same types of connections between visible and hidden layers.
- **No Intra-Layer Connections**: There are no connections within the visible layer or within the hidden layer, making the model computationally efficient.
- **Energy-Based Model**: RBMs associate high probability with low-energy configurations.

## Contributing

If you'd like to contribute to the development of this package, feel free to fork the repository and submit a pull request. Please make sure your contributions adhere to the coding style and include relevant tests.

## License

This package is licensed under the MIT License. See the [LICENSE](LICENSE) file for more information.