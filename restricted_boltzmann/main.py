import json
import os
from typing import Any, List, Optional, Tuple, Union


def _to_ascii_safe_path(path: str) -> str:
    """Convert a path to its 8.3 short (ASCII) form on Windows.

    TensorFlow's file I/O uses narrow (ANSI) strings on Windows and fails
    when directory paths contain non-ASCII characters. Converting to the
    8.3 short path (e.g. ``JOSEMO~1`` instead of ``José Moreno``) avoids
    this problem. The original path is returned unchanged on non-Windows
    systems, or when no short path can be resolved.

    Parameters
    ----------
    path : `str`
        Original file or directory path.

    Returns
    -------
    safe_path : `str`
        An ASCII-safe equivalent of the path, or the original path if no
        conversion was possible.
    """
    if os.name != "nt" or not path:
        return path
    try:
        import ctypes

        # Always work with an absolute path: GetShortPathNameW can return
        # broken relative results for relative inputs (e.g. only converting
        # the last component while leaving the non-ASCII parent unresolved).
        abs_path = os.path.abspath(path)

        # GetShortPathNameW requires the path to exist; if the last
        # component is not created yet, convert the nearest existing
        # ancestor (recursively) and re-append the missing components.
        if not os.path.exists(abs_path):
            parent = os.path.dirname(abs_path)
            if parent and parent != abs_path:
                return os.path.join(_to_ascii_safe_path(parent), os.path.basename(abs_path))
            return abs_path

        buf = ctypes.create_unicode_buffer(4096)
        result = ctypes.windll.kernel32.GetShortPathNameW(abs_path, buf, len(buf))
        if result == 0 or not buf.value:
            # No 8.3 name available (e.g. 8.3 generation disabled on volume)
            return abs_path
        return buf.value
    except (OSError, AttributeError, ValueError):
        return path


import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from IPython.display import clear_output
from sklearn.model_selection import train_test_split


class RestrictedBoltzmann:
    """A class that implements a Restricted Boltzmann Machine."""

    def __init__(self) -> None:
        self.vb: Optional[tf.Variable] = None
        self.hb: Optional[tf.Variable] = None
        self.W: Optional[tf.Variable] = None
        self.hidden_units: Optional[int] = None
        self.visible_units: Optional[int] = None

    def _sigmoid(self, x: Union[tf.Tensor, np.ndarray]) -> tf.Tensor:
        """Compute the sigmoid function.

        Parameters
        ----------
        x : `tf.Tensor` or `np.ndarray`
            Input tensor or array to apply the sigmoid function.

        Returns
        -------
        output : `tf.Tensor`
            The sigmoid of the input values.
        """
        return tf.nn.sigmoid(x)

    def _sample_h_given_v(self, v: Union[tf.Tensor, np.ndarray]) -> tf.Tensor:
        """Sample hidden units given visible units.

        Parameters
        ----------
        v : `tf.Tensor` or `np.ndarray`
            Visible unit activations.

        Returns
        -------
        h_samples : `tf.Tensor`
            Hidden unit activation probabilities. Note that soft sampling is
            used: units whose probability exceeds a random draw keep their
            probability value instead of a hard 0/1 decision.
        """
        probabilities = self._sigmoid(tf.matmul(v, self.W) + self.hb)
        # Use soft sampling to reduce sparsity - return probability values instead of hard binary decisions
        # This encourages non-zero activations and reduces the tendency toward sparse representations
        return tf.where(
            probabilities > tf.random.uniform(tf.shape(probabilities)),
            probabilities,  # Return the probability value (between 0 and 1)
            tf.zeros_like(probabilities),
        )

    def _sample_v_given_h(self, h: Union[tf.Tensor, np.ndarray]) -> tf.Tensor:
        """Sample visible units given hidden units.

        Parameters
        ----------
        h : `tf.Tensor` or `np.ndarray`
            Hidden unit activations.

        Returns
        -------
        v_samples : `tf.Tensor`
            Visible unit activation probabilities. Note that soft sampling is
            used: units whose probability exceeds a random draw keep their
            probability value instead of a hard 0/1 decision.
        """
        probabilities = self._sigmoid(tf.matmul(h, tf.transpose(self.W)) + self.vb)
        # Use soft sampling to reduce sparsity - return probability values instead of hard binary decisions
        # This encourages non-zero activations and reduces the tendency toward sparse representations
        return tf.where(
            probabilities > tf.random.uniform(tf.shape(probabilities)),
            probabilities,  # Return the probability value (between 0 and 1)
            tf.zeros_like(probabilities),
        )

    def _compute_free_energy(self, v: Union[tf.Tensor, np.ndarray]) -> tf.Tensor:
        """Compute the free energy of the visible units.

        Parameters
        ----------
        v : `tf.Tensor` or `np.ndarray`
            Visible unit activations.

        Returns
        -------
        free_energy : `tf.Tensor`
            The computed free energy values for each sample.
        """
        if not isinstance(v, tf.Tensor):
            v = tf.convert_to_tensor(v, dtype=tf.float32)
        vb_term = tf.reduce_sum(v * self.vb, axis=1)
        wx_b_term = tf.matmul(v, self.W) + self.hb
        hidden_term = tf.reduce_sum(tf.math.log(1 + tf.exp(wx_b_term)), axis=1)
        return -vb_term - hidden_term

    def _contrastive_divergence(
        self, v0: Union[tf.Tensor, np.ndarray], cd_k: int = 1
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """Perform contrastive divergence learning step.

        Parameters
        ----------
        v0 : `tf.Tensor` or `np.ndarray`
            Initial visible unit activations (training data batch).
        cd_k : `int`, optional
            Number of Gibbs sampling steps for the negative phase
            (default: 1, as in standard CD-1).

        Returns
        -------
        w_grad : `tf.Tensor`
            Weight gradient for update.
        vb_grad : `tf.Tensor`
            Visible bias gradient for update.
        hb_grad : `tf.Tensor`
            Hidden bias gradient for update.
        """
        h0 = self._sample_h_given_v(v0)
        vk = v0  # Start with the original data
        hk = None
        for _ in range(cd_k):  # k Gibbs steps (k=1 is standard)
            hk = self._sample_h_given_v(vk)
            vk = self._sample_v_given_h(hk)

        w_positive_grad = tf.matmul(tf.transpose(v0), h0) / tf.cast(tf.shape(v0)[0], tf.float32)
        w_negative_grad = tf.matmul(tf.transpose(vk), hk) / tf.cast(tf.shape(vk)[0], tf.float32)
        return (
            w_positive_grad - w_negative_grad,
            tf.reduce_mean(v0 - vk, axis=0),
            tf.reduce_mean(h0 - hk, axis=0),
        )

    def _compute_reconstruction_accuracy(
        self,
        original_data: Union[tf.Tensor, np.ndarray],
        reconstructed_data: Union[tf.Tensor, np.ndarray],
    ) -> float:
        """Compute the reconstruction accuracy between original and reconstructed data.

        Parameters
        ----------
        original_data : `tf.Tensor` or `np.ndarray`
            Original input data.
        reconstructed_data : `tf.Tensor` or `np.ndarray`
            Reconstructed output data from the model.

        Returns
        -------
        accuracy : `float`
            The reconstruction accuracy as a fraction of correctly
            reconstructed binary units.
        """
        # Binarize original and reconstructed data so that continuous
        # (soft) reconstruction probabilities can be compared fairly.
        original_binary = tf.cast(tf.greater_equal(original_data, 0.5), tf.float32)
        reconstructed_binary = tf.cast(tf.greater_equal(reconstructed_data, 0.5), tf.float32)
        return tf.reduce_mean(
            tf.cast(tf.equal(original_binary, reconstructed_binary), tf.float32)
        ).numpy()

    def reconstruct(self, data: np.ndarray) -> np.ndarray:
        """Reconstruct visible unit states from their hidden representation.

        The visible data is encoded to hidden probabilities, then decoded
        back to visible probabilities, which is the standard one-step
        Gibbs reconstruction of an RBM.

        Parameters
        ----------
        data : `np.ndarray`
            Visible unit states of shape (n_samples, visible_units).

        Returns
        -------
        reconstructed : `np.ndarray`
            Reconstructed visible unit probabilities of the same shape.

        Raises
        ------
        RuntimeError
            If the model has not been trained yet.
        """
        if self.W is None:
            raise RuntimeError("Model has not been initialized yet. Call train() first.")
        if data.shape[1] != self.W.shape[0]:
            raise ValueError(
                f"data has {data.shape[1]} features but the model expects "
                f"{self.W.shape[0]}. Pass the same data the model was trained on."
            )
        v = tf.cast(data, tf.float32)
        h_prob = tf.sigmoid(tf.matmul(v, self.W) + self.hb)
        v_rec = tf.sigmoid(tf.matmul(h_prob, tf.transpose(self.W)) + self.vb)
        return v_rec.numpy()

    def get_hidden_activations(
        self, data: Union[List[List[float]], tf.Tensor, np.ndarray]
    ) -> np.ndarray:
        """Extract hidden layer activations for the given input data.

        Parameters
        ----------
        data : `list` or `tf.Tensor`
            Input data as a list of lists or TensorFlow tensor.

        Returns
        -------
        activations : `np.ndarray`
            Hidden layer activation values for each sample.
        """
        if not isinstance(data, tf.Tensor):
            data = tf.convert_to_tensor(data, dtype=tf.float32)
        return self._sigmoid(tf.matmul(data, self.W) + self.hb).numpy()

    def transform(self, data: Union[List[List[float]], tf.Tensor, np.ndarray]) -> np.ndarray:
        """Encode input data into hidden unit activation probabilities.

        Alias of :meth:`get_hidden_activations`, following the common
        ``transform`` naming convention for feature extractors.

        Parameters
        ----------
        data : `list` or `tf.Tensor` or `np.ndarray`
            Input data as a list of lists, TensorFlow tensor or NumPy array.

        Returns
        -------
        activations : `np.ndarray`
            Hidden layer activation values for each sample.
        """
        return self.get_hidden_activations(data)

    def sample(
        self, n_samples: int = 1, n_steps: int = 10, seed: Optional[int] = None
    ) -> np.ndarray:
        """Generate binary samples of the visible units using Gibbs sampling.

        Starts from random binary visible states and alternates hidden and
        visible Gibbs steps to draw new samples from the model distribution.

        Parameters
        ----------
        n_samples : `int`, optional
            Number of samples to generate (default: 1).
        n_steps : `int`, optional
            Number of Gibbs sampling steps (default: 10).
        seed : `int`, optional
            Random seed for reproducible sampling (default: None).

        Returns
        -------
        samples : `np.ndarray`
            Generated binary samples of shape (n_samples, visible_units).

        Raises
        ------
        RuntimeError
            If the model has not been initialized yet.
        """
        if self.W is None or self.vb is None or self.hb is None:
            raise RuntimeError("Model has not been initialized yet. Call train() first.")
        if seed is not None:
            tf.random.set_seed(seed)
        # Start from random binary visible states
        v = tf.cast(tf.random.uniform((n_samples, self.visible_units)) < 0.5, tf.float32)
        for _ in range(n_steps):
            h_prob = self._sigmoid(tf.matmul(v, self.W) + self.hb)
            h = tf.cast(tf.random.uniform(tf.shape(h_prob)) < h_prob, tf.float32)
            v_prob = self._sigmoid(tf.matmul(h, tf.transpose(self.W)) + self.vb)
            v = tf.cast(tf.random.uniform(tf.shape(v_prob)) < v_prob, tf.float32)
        return v.numpy()

    def train(
        self,
        data: Union[List[List[float]], tf.Tensor, np.ndarray],
        hidden_units: int,
        visible_units: int,
        alpha: float = 1.0,
        epochs: int = 25,
        batch_size: int = 100,
        plot: bool = True,
        verbose: bool = False,
        test_size: float = 0.2,
        early_stopping_patience: int = 5,
        decay_rate: float = 0.95,
        l2_regularization: float = 1e-6,
        diversity_regularization: float = 1e-6,
        random_state: int = 42,
        seed: Optional[int] = None,
    ) -> None:
        """Trains the Restricted Boltzmann Machine on the provided data.

        Parameters
        ----------
        data : `list` or `tf.Tensor`
            Training data as a list of lists or TensorFlow tensor.
        hidden_units : `int`
            Number of hidden units in the RBM.
        visible_units : `int`
            Number of visible units (matching input dimension).
        alpha : `float`, optional
            Learning rate for weight updates (default: 1.0).
        epochs : `int`, optional
            Number of training epochs (default: 25).
        batch_size : `int`, optional
            Size of batches for training (default: 100).
        plot : `bool`, optional
            Whether to plot reconstruction errors during training (default: True).
        verbose : `bool`, optional
            Whether to print training progress (default: False).
        test_size : `float`, optional
            Fraction of data to use for testing (default: 0.2).
        early_stopping_patience : `int`, optional
            Number of epochs without improvement before stopping (default: 5).
        decay_rate : `float`, optional
            Learning rate decay factor when early stopping triggers (default: 0.95).
        l2_regularization : `float`, optional
            L2 regularization strength to reduce sparsity (default: 1e-6).
        diversity_regularization : `float`, optional
            Diversity regularization strength to reduce feature redundancy (default: 1e-6).
        random_state : `int`, optional
            Seed for the train/test split (default: 42).
        seed : `int`, optional
            Random seed for weight initialization and sampling, making the
            training reproducible (default: None).

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If hidden_units <= 0, visible_units <= 0, or data is empty.
        """
        # Input validation
        if hidden_units <= 0:
            raise ValueError(f"hidden_units must be positive, got {hidden_units}")
        if visible_units <= 0:
            raise ValueError(f"visible_units must be positive, got {visible_units}")

        if isinstance(data, tf.Tensor):
            data = data.numpy()
        elif not isinstance(data, np.ndarray):
            data = np.array(data)

        data = data.astype(np.float32)

        if data.size == 0:
            raise ValueError("Input data cannot be empty.")
        if data.shape[1] != visible_units:
            raise ValueError(
                f"Data dimension ({data.shape[1]}) does not match visible_units ({visible_units})"
            )

        if seed is not None:
            np.random.seed(seed)
            tf.random.set_seed(seed)

        # Split the dataset into train and test sets
        train_data, test_data = train_test_split(
            data, test_size=test_size, random_state=random_state
        )
        train_dataset = (
            tf.data.Dataset.from_tensor_slices(train_data)
            .shuffle(buffer_size=len(train_data))
            .batch(batch_size)
            .prefetch(buffer_size=tf.data.AUTOTUNE)
        )
        test_dataset = tf.data.Dataset.from_tensor_slices(test_data).batch(batch_size)

        self.hidden_units = hidden_units
        self.visible_units = visible_units

        # Initialize weights and biases if self.W, self.vb and self.hb are None
        if self.W is None and self.vb is None and self.hb is None:
            # Use larger standard deviation to reduce sparsity in initial weights
            self.W = tf.Variable(
                tf.random.truncated_normal([self.visible_units, self.hidden_units], stddev=0.2)
            )
            # Initialize biases with small positive values to encourage non-zero activations
            self.vb = tf.Variable(tf.ones([self.visible_units]) * 1e-6)
            self.hb = tf.Variable(tf.ones([self.hidden_units]) * 1e-6)
            if verbose:
                print("Weights, visible biases and hidden biases were initialized.")
        train_errors = []
        test_errors = []
        train_accuracies = []
        test_accuracies = []

        best_test_error = float("inf")
        patience_counter = 0

        for epoch in range(epochs):
            for batch in train_dataset:
                w_grad, vb_grad, hb_grad = self._contrastive_divergence(batch)

                # Update weights and biases with the current learning rate
                # Apply L2 regularization (weight decay) to reduce sparsity
                l2_penalty = l2_regularization * self.W

                # Apply diversity regularization to reduce feature redundancy
                with tf.GradientTape() as tape:
                    tape.watch(self.W)
                    diversity_penalty = self.apply_diversity_regularization(
                        diversity_regularization
                    )
                diversity_grad = tape.gradient(diversity_penalty, self.W)

                # Combine both penalties for weight updates
                self.W.assign_add(alpha * (w_grad - l2_penalty - diversity_grad))
                self.vb.assign_add(alpha * vb_grad)
                self.hb.assign_add(alpha * hb_grad)

            # Compute reconstruction error for training data
            train_error = 0.0
            train_accuracy = 0.0
            num_batches_train = 0

            for batch in train_dataset:
                v_reconstructed_batch = self._sample_v_given_h(self._sample_h_given_v(batch))
                train_error += tf.reduce_mean(tf.square(batch - v_reconstructed_batch)).numpy()
                train_accuracy += self._compute_reconstruction_accuracy(
                    batch, v_reconstructed_batch
                )
                num_batches_train += 1

            train_error /= num_batches_train
            train_accuracy /= num_batches_train
            train_errors.append(train_error)
            train_accuracies.append(train_accuracy)

            # Compute reconstruction error for test data
            test_error = 0.0
            test_accuracy = 0.0
            num_batches_test = 0

            for batch in test_dataset:
                v_reconstructed_batch = self._sample_v_given_h(self._sample_h_given_v(batch))
                test_error += tf.reduce_mean(tf.square(batch - v_reconstructed_batch)).numpy()
                test_accuracy += self._compute_reconstruction_accuracy(batch, v_reconstructed_batch)
                num_batches_test += 1

            test_error /= num_batches_test
            test_accuracy /= num_batches_test
            test_errors.append(test_error)
            test_accuracies.append(test_accuracy)

            if verbose:
                print(
                    f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_error:.4f}, Train Accuracy: {train_accuracy:.4f}, Test Loss: {test_error:.4f}, Test Accuracy: {test_accuracy:.4f}"
                )

            if plot and (epoch % 5 == 0 or epoch == epochs - 1):
                clear_output(wait=True)
                sns.set_theme(style="whitegrid")
                plt.plot(train_errors, label="Train Reconstruction Error", color="blue")
                plt.plot(test_errors, label="Test Reconstruction Error", color="red")
                plt.ylabel("Error")
                plt.xlabel("Epoch")
                plt.legend()
                plt.show()

            # Early stopping logic
            if test_error < best_test_error:
                best_test_error = test_error
                patience_counter = 0
            else:
                patience_counter += 1
                # Decay the learning rate when training stagnates
                alpha *= decay_rate

            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    def train_genetic(
        self,
        data: Union[List[List[float]], tf.Tensor, np.ndarray],
        hidden_units: int,
        visible_units: int,
        population_size: int = 20,
        generations: int = 50,
        mutation_rate: float = 0.1,
        crossover_rate: float = 0.7,
        elite_size: int = 2,
        tournament_size: int = 3,
        plot: bool = True,
        verbose: bool = False,
        test_size: float = 0.2,
        warm_start: bool = False,
        warm_start_variation: float = 0.05,
        random_state: int = 42,
        seed: Optional[int] = None,
        max_fitness_samples: int = 200,
    ) -> None:
        """Trains the Restricted Boltzmann Machine using a genetic algorithm.

        Evolves a population of candidate weight matrices (each individual
        encodes the weights ``W`` and biases ``vb``/``hb``) through selection,
        crossover and mutation, using reconstruction error on a validation set
        as the fitness criterion. The fittest individual found is assigned to
        the model at the end of the evolution.

        Parameters
        ----------
        data : `list` or `tf.Tensor`
            Training data as a list of lists or TensorFlow tensor.
        hidden_units : `int`
            Number of hidden units in the RBM.
        visible_units : `int`
            Number of visible units (matching input dimension).
        population_size : `int`, optional
            Number of individuals in the population (default: 20).
        generations : `int`, optional
            Number of generations to evolve (default: 50).
        mutation_rate : `float`, optional
            Probability of mutating each gene (default: 0.1).
        crossover_rate : `float`, optional
            Probability of applying crossover between two parents (default: 0.7).
        elite_size : `int`, optional
            Number of best individuals preserved unchanged into the next
            generation (default: 2).
        tournament_size : `int`, optional
            Number of individuals competing in each tournament selection
            (default: 3).
        plot : `bool`, optional
            Whether to plot fitness over generations (default: True).
        verbose : `bool`, optional
            Whether to print training progress (default: False).
        test_size : `float`, optional
            Fraction of data to use for validation/fitness evaluation
            (default: 0.2).
        warm_start : `bool`, optional
            If True, initializes the population by reusing the current model
            weights (``self.W``, ``self.vb``, ``self.hb``) with a small
            Gaussian variation instead of generating fully random individuals.
            Requires the model to have been previously trained or initialized
            (default: False).
        warm_start_variation : `float`, optional
            Standard deviation of the Gaussian noise added to the current
            weights when ``warm_start=True`` (default: 0.05).
        random_state : `int`, optional
            Seed for the train/validation split (default: 42).
        seed : `int`, optional
            Random seed for the population initialization and evolution,
            making the search reproducible (default: None).
        max_fitness_samples : `int`, optional
            Maximum number of validation samples used for fitness evaluation
            (default: 200).

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If hidden_units <= 0, visible_units <= 0, data is empty,
            population_size < 2, or elite_size >= population_size.
            If warm_start=True but the model has not been initialized yet.
        """
        # Input validation
        if hidden_units <= 0:
            raise ValueError(f"hidden_units must be positive, got {hidden_units}")
        if visible_units <= 0:
            raise ValueError(f"visible_units must be positive, got {visible_units}")
        if population_size < 2:
            raise ValueError(f"population_size must be at least 2, got {population_size}")
        if elite_size >= population_size:
            raise ValueError(
                f"elite_size ({elite_size}) must be smaller than population_size ({population_size})"
            )

        if isinstance(data, tf.Tensor):
            data = data.numpy()
        elif not isinstance(data, np.ndarray):
            data = np.array(data)

        data = data.astype(np.float32)

        if data.size == 0:
            raise ValueError("Input data cannot be empty.")
        if data.shape[1] != visible_units:
            raise ValueError(
                f"Data dimension ({data.shape[1]}) does not match visible_units ({visible_units})"
            )

        if seed is not None:
            np.random.seed(seed)

        # Split the dataset into train and validation sets
        train_data, val_data = train_test_split(
            data, test_size=test_size, random_state=random_state
        )

        # Use a bounded subset of validation data for fitness evaluation for speed
        val_subset = val_data[:max_fitness_samples]

        def _sigmoid(x: np.ndarray) -> np.ndarray:
            """Numerically stable sigmoid for numpy arrays."""
            return 1.0 / (1.0 + np.exp(-x))

        def _random_individual() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Create a random individual encoding (W, vb, hb)."""
            W = np.random.randn(visible_units, hidden_units).astype(np.float32) * 0.2
            vb = np.ones(visible_units, dtype=np.float32) * 1e-6
            hb = np.ones(hidden_units, dtype=np.float32) * 1e-6
            return (W, vb, hb)

        def _warm_start_individual() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Create an individual by reusing the current model weights with
            a small Gaussian variation added to each parameter.

            Returns
            -------
            individual : `Tuple[np.ndarray, np.ndarray, np.ndarray]`
                A tuple (W, vb, hb) derived from the current model weights
                plus Gaussian noise with standard deviation
                ``warm_start_variation``.
            """
            W = (
                self.W.numpy().copy()
                + np.random.randn(visible_units, hidden_units).astype(np.float32)
                * warm_start_variation
            )
            vb = (
                self.vb.numpy().copy()
                + np.random.randn(visible_units).astype(np.float32) * warm_start_variation
            )
            hb = (
                self.hb.numpy().copy()
                + np.random.randn(hidden_units).astype(np.float32) * warm_start_variation
            )
            return (W, vb, hb)

        def _fitness(W: np.ndarray, vb: np.ndarray, hb: np.ndarray) -> float:
            """Compute fitness as the inverse of reconstruction error.

            Evaluated with numpy to avoid creating TensorFlow variables for
            every individual.
            """
            h = 1.0 / (1.0 + np.exp(-(val_subset @ W + hb)))
            v_recon = 1.0 / (1.0 + np.exp(-(h @ W.T + vb)))
            error = np.mean(np.square(val_subset - v_recon))
            return 1.0 / (1.0 + error)

        def _tournament_select(
            population: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
            fitnesses: np.ndarray,
            k: int,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Select the fittest individual from a random tournament."""
            idx = np.random.choice(len(population), size=k, replace=False)
            best = idx[np.argmax(fitnesses[idx])]
            return population[best]

        def _crossover(
            p1: Tuple[np.ndarray, np.ndarray, np.ndarray],
            p2: Tuple[np.ndarray, np.ndarray, np.ndarray],
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Blend crossover (BLX-alpha) for real-valued genes."""
            alpha = 0.5
            child = []
            for a, b in zip(p1, p2):
                lo = np.minimum(a, b) - alpha * np.abs(a - b)
                hi = np.maximum(a, b) + alpha * np.abs(a - b)
                c = lo + np.random.rand(*a.shape).astype(np.float32) * (hi - lo)
                child.append(c)
            return (child[0], child[1], child[2])

        def _mutate(
            individual: Tuple[np.ndarray, np.ndarray, np.ndarray],
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Apply Gaussian mutation to each gene with probability mutation_rate."""
            W, vb, hb = individual
            W = (
                W
                + (np.random.rand(*W.shape) < mutation_rate)
                * np.random.randn(*W.shape).astype(np.float32)
                * 0.1
            )
            vb = (
                vb
                + (np.random.rand(*vb.shape) < mutation_rate)
                * np.random.randn(*vb.shape).astype(np.float32)
                * 0.1
            )
            hb = (
                hb
                + (np.random.rand(*hb.shape) < mutation_rate)
                * np.random.randn(*hb.shape).astype(np.float32)
                * 0.1
            )
            return (W, vb, hb)

        # Validate warm-start prerequisites
        if warm_start:
            if self.W is None or self.vb is None or self.hb is None:
                raise ValueError(
                    "warm_start=True requires the model to have been previously "
                    "trained or initialized. Call train() first or set warm_start=False."
                )
            if self.W.shape != (visible_units, hidden_units):
                raise ValueError(
                    f"Current model weights shape {self.W.shape} does not match "
                    f"the requested (visible_units={visible_units}, hidden_units={hidden_units}). "
                    "Re-train the model with matching dimensions or set warm_start=False."
                )

        # Initialize the population
        if warm_start:
            population = [_warm_start_individual() for _ in range(population_size)]
        else:
            population = [_random_individual() for _ in range(population_size)]

        best_fitness_history = []
        avg_fitness_history = []

        for gen in range(generations):
            fitnesses = np.array([_fitness(*ind) for ind in population])
            best_fitness = float(np.max(fitnesses))
            avg_fitness = float(np.mean(fitnesses))
            best_fitness_history.append(best_fitness)
            avg_fitness_history.append(avg_fitness)

            if verbose:
                print(
                    f"Generation {gen + 1}/{generations} - Best Fitness: {best_fitness:.4f}, "
                    f"Avg Fitness: {avg_fitness:.4f}"
                )

            if plot and (gen % 5 == 0 or gen == generations - 1):
                clear_output(wait=True)
                sns.set_theme(style="whitegrid")
                plt.plot(best_fitness_history, label="Best Fitness", color="blue")
                plt.plot(avg_fitness_history, label="Average Fitness", color="orange")
                plt.ylabel("Fitness")
                plt.xlabel("Generation")
                plt.legend()
                plt.show()

            # Build the next generation
            new_population = []

            # Elitism: preserve the best individuals unchanged
            elite_indices = np.argsort(fitnesses)[-elite_size:]
            for idx in elite_indices:
                new_population.append(population[idx])

            # Fill the rest of the population with offspring
            while len(new_population) < population_size:
                p1 = _tournament_select(population, fitnesses, tournament_size)
                p2 = _tournament_select(population, fitnesses, tournament_size)
                if np.random.rand() < crossover_rate:
                    child = _crossover(p1, p2)
                else:
                    child = p1
                child = _mutate(child)
                new_population.append(child)

            population = new_population

        # Assign the fittest individual to the model
        final_fitnesses = np.array([_fitness(*ind) for ind in population])
        best_idx = int(np.argmax(final_fitnesses))
        best_W, best_vb, best_hb = population[best_idx]

        self.hidden_units = hidden_units
        self.visible_units = visible_units
        self.W = tf.Variable(best_W)
        self.vb = tf.Variable(best_vb)
        self.hb = tf.Variable(best_hb)

        if verbose:
            print(f"Best fitness: {final_fitnesses[best_idx]:.4f}")

    def save_model(self, checkpoint_dir: str) -> None:
        """Save the model's weights and biases to a checkpoint directory.

        Parameters
        ----------
        checkpoint_dir : `str`
            Directory path where the model checkpoint will be saved.
        """
        if self.W is None or self.vb is None or self.hb is None:
            raise RuntimeError("Model has not been initialized yet. Call train() first.")
        # Create the directory first (Python handles Unicode paths fine),
        # then convert to an ASCII-safe short path for TensorFlow, which
        # cannot write to paths with non-ASCII characters on Windows.
        os.makedirs(os.path.abspath(checkpoint_dir), exist_ok=True)
        checkpoint_dir = _to_ascii_safe_path(checkpoint_dir)
        checkpoint = tf.train.Checkpoint(W=self.W, vb=self.vb, hb=self.hb)
        checkpoint_prefix = os.path.join(checkpoint_dir, "ckpt")
        checkpoint.save(file_prefix=checkpoint_prefix)
        # Save architecture metadata so load_model can infer the dimensions
        meta = {
            "hidden_units": int(self.hb.shape[0]),
            "visible_units": int(self.vb.shape[0]),
        }
        with open(os.path.join(checkpoint_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)

    def load_model(
        self,
        checkpoint_dir: str,
        hidden_units: Optional[int] = None,
        visible_units: Optional[int] = None,
    ) -> None:
        """Load the model's weights and biases from a checkpoint directory.

        Parameters
        ----------
        checkpoint_dir : `str`
            Directory path containing the saved model checkpoint.
        hidden_units : `int`, optional
            Number of hidden units in the RBM (must match original training).
            If omitted, the dimensions are read from the ``meta.json`` file
            saved by :meth:`save_model`.
        visible_units : `int`, optional
            Number of visible units (must match original training).
            If omitted, the dimensions are read from ``meta.json``.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If dimensions are not provided and no metadata file is found.
        """
        checkpoint_dir = _to_ascii_safe_path(checkpoint_dir)
        if hidden_units is None or visible_units is None:
            meta_path = os.path.join(checkpoint_dir, "meta.json")
            if not os.path.exists(meta_path):
                raise ValueError(
                    "hidden_units and visible_units are required when the "
                    "checkpoint was not saved with save_model() or has no "
                    "meta.json file."
                )
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            hidden_units = hidden_units if hidden_units is not None else meta["hidden_units"]
            visible_units = visible_units if visible_units is not None else meta["visible_units"]
        self.hidden_units = hidden_units
        self.visible_units = visible_units
        checkpoint = tf.train.Checkpoint(
            W=tf.Variable(tf.zeros([self.visible_units, self.hidden_units])),
            vb=tf.Variable(tf.zeros([self.visible_units])),
            hb=tf.Variable(tf.zeros([self.hidden_units])),
        )
        status = checkpoint.restore(tf.train.latest_checkpoint(checkpoint_dir))
        status.assert_consumed()
        self.W = checkpoint.W
        self.vb = checkpoint.vb
        self.hb = checkpoint.hb

    def predict(self, data: Union[List[List[float]], tf.Tensor]) -> np.ndarray:
        """Predicts visible unit activations for given input data.

        Parameters
        ----------
        data : `list` or `tf.Tensor`
            Input data as a list of lists or TensorFlow tensor.

        Returns
        -------
        predictions : `np.ndarray`
            Predicted visible unit activation probabilities (values between
            0 and 1) for each sample.
        """
        if not isinstance(data, tf.Tensor):
            data = tf.convert_to_tensor(data, dtype=tf.float32)
        return self._sample_v_given_h(self._sample_h_given_v(data)).numpy()

    def predict_proba(self, data: Union[List[List[float]], tf.Tensor]) -> np.ndarray:
        """Predicts probabilities of visible unit activations for given input data.

        Parameters
        ----------
        data : `list` or `tf.Tensor`
            Input data as a list of lists or TensorFlow tensor.

        Returns
        -------
        probabilities : `np.ndarray`
            Predicted probabilities (between 0 and 1) for each visible unit.
        """
        if not isinstance(data, tf.Tensor):
            data = tf.convert_to_tensor(data, dtype=tf.float32)
        return self._sigmoid(
            tf.matmul(self._sigmoid(tf.matmul(data, self.W) + self.hb), tf.transpose(self.W))
            + self.vb
        ).numpy()

    def summary(self) -> None:
        """Print a detailed summary of the model architecture and parameters.

        Displays layer types, shapes, parameter counts, and total model size.
        Prints "Model has not been initialized yet." if weights are not set.
        """
        if self.W is None or self.vb is None or self.hb is None:
            print("Model has not been initialized yet.")
            return

        # Calculate the number of parameters for each component
        num_weights = np.prod(self.W.shape)
        num_visible_biases = self.vb.numpy().size
        num_hidden_biases = self.hb.numpy().size
        total_params = num_weights + num_visible_biases + num_hidden_biases

        # Model details
        visible_shape = tuple(self.vb.shape)
        hidden_shape = tuple(self.hb.shape)

        # Print the summary in a more detailed and formatted manner
        print("=" * 50)
        print(f"{'Model Summary':^50}")
        print("=" * 50)
        print(f"{'Layer':<20} {'Type':<15} {'Shape':<25} {'Parameters':<25}")
        print("-" * 75)

        # Visible layer
        visible_shape_str = str(visible_shape).replace(",", ", ")
        print(
            f"{'Visible Layer':<20} {'Bias':<15} {visible_shape_str:<25} {num_visible_biases:<25}"
        )

        # Weights between layers
        weight_shape = tuple(self.W.shape)
        weight_shape_str = str(weight_shape).replace(",", ", ")
        print(f"{'(Vis -> Hidden)':<20} {'Weight':<15} {weight_shape_str:<25} {num_weights:<25}")

        # Hidden layer
        hidden_shape_str = str(hidden_shape).replace(",", ", ")
        print(f"{'Hidden Layer':<20} {'Bias':<15} {hidden_shape_str:<25} {num_hidden_biases:<25}")

        print("-" * 75)
        print(f"{'Total Layers':<40} {2:<25}")
        print(f"{'Total Parameters':<40} {total_params:<25}")
        print(f"{'Model Size (Approx)':<40} {total_params * 4 / (1024**2):.2f} MB")
        print("=" * 50)

    def plot_distributions(self, title: str = "Distributions of Weights and Biases") -> None:
        """Plot histograms of weights and biases distributions.

        Parameters
        ----------
        title : `str`, optional
            Title for the plot (default: "Distributions of Weights and Biases").

        Returns
        -------
        None
        """
        sns.set_theme(style="whitegrid")
        plt.figure(figsize=(12, 4))

        # Plot weights distribution
        plt.subplot(1, 3, 1)
        plt.hist(self.W.numpy().flatten(), bins=50, alpha=0.75, color="blue")
        plt.title("Weights Distribution")

        # Plot visible biases distribution
        plt.subplot(1, 3, 2)
        plt.hist(self.vb.numpy().flatten(), bins=50, alpha=0.75, color="green")
        plt.title("Visible Biases Distribution")

        # Plot hidden biases distribution
        plt.subplot(1, 3, 3)
        plt.hist(self.hb.numpy().flatten(), bins=50, alpha=0.75, color="red")
        plt.title("Hidden Biases Distribution")

        plt.tight_layout()
        plt.suptitle(title, y=1.02)
        plt.show()

    def apply_diversity_regularization(self, regularization_strength: float = 1e-6) -> tf.Tensor:
        """Apply diversity regularization to encourage different hidden units to learn different features.

        Adds a penalty term that discourages hidden units from having similar activation patterns.

        Parameters
        ----------
        regularization_strength : `float`, optional
            Strength of the diversity regularization (default: 1e-6).

        Returns
        -------
        diversity_penalty : `tf.Tensor`
            The computed diversity regularization penalty for use in training loss.
        """
        if self.W is None:
            return tf.constant(0.0)
        n_hidden = self.W.shape[1]
        if n_hidden < 2:
            return tf.constant(0.0)

        # Diversity penalty computed directly from W (deterministic and cheap):
        # normalize the weight columns and sum the absolute values of the
        # off-diagonal entries of their Gram matrix, which measures how
        # redundant the hidden units' preferred features are.
        col_norms = tf.norm(self.W, axis=0, keepdims=True) + 1e-8
        W_normalized = self.W / col_norms
        corr_matrix = tf.matmul(W_normalized, W_normalized, transpose_a=True)

        mask = 1.0 - tf.eye(n_hidden, dtype=tf.float32)
        diversity_penalty = (
            regularization_strength
            * tf.reduce_sum(tf.abs(corr_matrix) * mask)
            / (n_hidden * (n_hidden - 1))
        )

        return diversity_penalty

    def summarize_statistics(self) -> None:
        """Print summary statistics for weights and biases.

        Displays mean, standard deviation, and sparsity metrics for each component.
        Prints a formatted table with statistical summaries of the model parameters.
        """
        print("=" * 50)
        print(f"{'Summary Statistics':^50}")
        print("=" * 50)
        # Weights statistics
        weights = self.W.numpy()
        print("Weights:")
        print("-" * 75)
        print(
            f"Mean: {np.mean(weights):>10.4f}, Std: {np.std(weights):>10.4f}, Sparsity: {np.sum(weights <= 1e-9) / len(weights.flatten()):>10.4f}"
        )

        # Visible biases statistics
        visible_biases = self.vb.numpy()
        print("Visible Biases:")
        print("-" * 75)
        print(f"Mean: {np.mean(visible_biases):>10.4f}, Std: {np.std(visible_biases):>10.4f}")

        # Hidden biases statistics
        hidden_biases = self.hb.numpy()
        print("Hidden Biases:")
        print("-" * 75)
        print(f"Mean: {np.mean(hidden_biases):>10.4f}, Std: {np.std(hidden_biases):>10.4f}")
        print("=" * 50)
