import base64
import datetime
import io
import os
import warnings
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import seaborn as sns
from PIL import Image
from plotly.offline import plot


class RBMReportGenerator:
    def __init__(self, folder_path: str = "reports") -> None:
        self.folder_path = folder_path
        os.makedirs(self.folder_path, exist_ok=True)
        plt.ioff()
        # Modern color palette
        self.colors: Dict[str, str] = {
            "bg": "#f8f9fa",
            "card": "#ffffff",
            "text": "#212529",
            "primary": "#4361ee",
        }

    def _get_base64(self, fig: plt.Figure, dpi: int = 120) -> str:
        """Convert a matplotlib figure to a base64-encoded PNG string.

        Parameters
        ----------
        fig : `plt.Figure`
            The matplotlib figure to convert.
        dpi : `int`, optional
            Resolution of the output image (default: 120).

        Returns
        -------
        base64_str : `str`
            Base64-encoded PNG representation of the figure.
        """
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=dpi, facecolor="white")
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def _calc_sparsity(self, activations: np.ndarray, threshold: float = 1e-2) -> float:
        """Calculate the percentage of neurons with near-zero activity.

        Parameters
        ----------
        activations : `np.ndarray`
            Hidden unit activations of shape (n_samples, n_hidden_units).
        threshold : `float`, optional
            Activation values below this threshold are considered "near-zero"
            (default: 1e-2).

        Returns
        -------
        sparsity : `float`
            Percentage of activations below the threshold.
        """
        return float(np.mean(activations < threshold) * 100)

    def _validate_inputs(
        self,
        hidden_activations: np.ndarray,
        input_data: np.ndarray,
        num_samples: int,
    ) -> int:
        """Validate the inputs to the generate method.

        Parameters
        ----------
        hidden_activations : `np.ndarray`
            Hidden unit activations of shape (n_samples, n_hidden_units).
        input_data : `np.ndarray`
            Input data of shape (n_samples, n_features).
        num_samples : `int`
            Number of samples to display in the report.

        Returns
        -------
        num_samples : `int`
            The validated (clamped) number of samples to display.

        Raises
        ------
        ValueError
            If inputs are empty, have mismatched sample counts, or
            `num_samples` is not positive.
        """
        if not isinstance(hidden_activations, np.ndarray) or not isinstance(input_data, np.ndarray):
            raise ValueError("hidden_activations and input_data must be numpy arrays.")

        if hidden_activations.ndim != 2:
            raise ValueError(
                f"hidden_activations must be 2D, got shape {hidden_activations.shape}."
            )
        if input_data.ndim != 2:
            raise ValueError(f"input_data must be 2D, got shape {input_data.shape}.")

        if hidden_activations.shape[0] == 0 or input_data.shape[0] == 0:
            raise ValueError("hidden_activations and input_data must not be empty.")

        if hidden_activations.shape[0] != input_data.shape[0]:
            raise ValueError(
                "hidden_activations and input_data must have the same number of samples. "
                f"Got {hidden_activations.shape[0]} and {input_data.shape[0]}."
            )

        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}.")

        return min(num_samples, len(input_data))

    def _pad_to_square(self, sample: np.ndarray) -> np.ndarray:
        """Pad a 1D sample to the nearest perfect square for image display.

        Parameters
        ----------
        sample : `np.ndarray`
            A 1D array of feature values.

        Returns
        -------
        padded : `np.ndarray`
            A 1D array padded with zeros to the next perfect square length.
        """
        size = sample.size
        side = int(np.ceil(np.sqrt(size)))
        padded_size = side * side
        if padded_size == size:
            return sample
        padded = np.zeros(padded_size, dtype=sample.dtype)
        padded[:size] = sample
        return padded

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        """Numerically stable sigmoid.

        Casts to float64 and clips the exponent: exp(500) is representable in
        float64 but overflows float32 (as returned by TensorFlow variables).
        """
        x = np.asarray(x, dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    def _gibbs_gif(
        self,
        weights: np.ndarray,
        visible_bias: np.ndarray,
        hidden_bias: np.ndarray,
        n_frames: int = 24,
        seed: int = 42,
    ) -> str:
        """Animate one Gibbs sampling chain of the RBM as a base64 GIF.

        Each frame shows the visible layer after one alternating Gibbs step:
        sample hidden units from p(h|v), then visible units from p(v|h).

        Parameters
        ----------
        weights : `np.ndarray`
            Weight matrix of shape (n_visible, n_hidden).
        visible_bias : `np.ndarray`
            Visible biases of shape (n_visible,).
        hidden_bias : `np.ndarray`
            Hidden biases of shape (n_hidden,).
        n_frames : `int`, optional
            Number of Gibbs steps (frames) in the animation (default: 24).
        seed : `int`, optional
            Seed for the reproducible random initialization (default: 42).

        Returns
        -------
        gif_base64 : `str`
            Base64-encoded GIF image.
        """
        rng = np.random.default_rng(seed)
        n_visible, n_hidden = weights.shape
        v = (rng.random(n_visible) > 0.5).astype(np.float32)

        padded = self._pad_to_square(v)
        side = int(np.sqrt(padded.size))

        frames = []
        for _ in range(n_frames):
            # p(h | v) -> sample h; p(v | h) -> sample v
            h_prob = self._sigmoid(v @ weights + hidden_bias)
            h = (rng.random(n_hidden) < h_prob).astype(np.float32)
            v_prob = self._sigmoid(h @ weights.T + visible_bias)
            v = (rng.random(n_visible) < v_prob).astype(np.float32)
            frames.append(self._pad_to_square(v).reshape(side, side))

        images = []
        for frame in frames:
            fig, ax = plt.subplots(figsize=(2.4, 2.4), dpi=80)
            ax.imshow(frame, cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            fig.tight_layout(pad=0)
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            plt.close(fig)
            images.append(Image.open(buf).convert("P"))

        buf = io.BytesIO()
        images[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=images[1:],
            duration=350,
            loop=0,
        )
        return base64.b64encode(buf.getvalue()).decode()

    def _weights_gif(
        self,
        weights: np.ndarray,
        activations: np.ndarray,
        max_frames: int = 40,
    ) -> str:
        """Animate the learned weight template of each hidden unit as a GIF.

        Each frame shows one column of W the feature template a hidden unit
        detects along with that unit's mean activation on the dataset.

        Parameters
        ----------
        weights : `np.ndarray`
            Weight matrix of shape (n_features, n_hidden_units).
        activations : `np.ndarray`
            Hidden activations of shape (n_samples, n_hidden_units), used to
            report each unit's mean activation in the frame title.
        max_frames : `int`, optional
            Maximum number of units to display (default: 40). When there are
            more units, a uniform subset is shown.

        Returns
        -------
        gif_base64 : `str`
            Base64-encoded GIF image.
        """
        n_features, n_hidden = weights.shape
        idx = np.linspace(0, n_hidden - 1, min(max_frames, n_hidden)).astype(int)

        padded = self._pad_to_square(weights[:, 0])
        side = int(np.sqrt(padded.size))
        vmax = float(np.max(np.abs(weights))) or 1.0

        images = []
        for t in idx:
            template = self._pad_to_square(weights[:, t]).reshape(side, side)
            mean_act = (
                float(np.mean(activations[:, t])) if activations.shape[1] == n_hidden else 0.0
            )

            fig, ax = plt.subplots(figsize=(2.6, 2.9), dpi=80)
            im = ax.imshow(template, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax.set_title(f"Unit {t} - mean activation {mean_act:.2f}", fontsize=9)
            ax.axis("off")
            fig.tight_layout(pad=0.2)
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            plt.close(fig)
            images.append(Image.open(buf).convert("P"))

        buf = io.BytesIO()
        images[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=images[1:],
            duration=500,
            loop=0,
        )
        return base64.b64encode(buf.getvalue()).decode()

    def _traversal_gif(
        self,
        input_data: np.ndarray,
        weights: np.ndarray,
        visible_bias: np.ndarray,
        hidden_bias: np.ndarray,
        n_frames: int = 16,
    ) -> str:
        """Animate a latent traversal between two input samples as a GIF.

        Linearly interpolates between two visible samples, encodes the result
        through the RBM and decodes it back, showing the reconstruction morph
        from one sample into the other through the learned latent space.

        Parameters
        ----------
        input_data : `np.ndarray`
            Input samples of shape (n_samples, n_features).
        weights : `np.ndarray`
            Weight matrix of shape (n_features, n_hidden_units).
        visible_bias : `np.ndarray`
            Visible biases of shape (n_features,).
        hidden_bias : `np.ndarray`
            Hidden biases of shape (n_hidden_units,).
        n_frames : `int`, optional
            Number of interpolation steps (default: 16).

        Returns
        -------
        gif_base64 : `str`
            Base64-encoded GIF image.
        """
        n_features = weights.shape[0]
        # pick two distinct, non-trivial samples
        on_counts = input_data.sum(axis=1)
        candidates = np.where(on_counts > 0)[0]
        if len(candidates) >= 2:
            i, j = candidates[0], candidates[-1]
        else:
            i, j = 0, min(1, input_data.shape[0] - 1)

        padded = self._pad_to_square(input_data[i])
        side = int(np.sqrt(padded.size))

        images = []
        for t in np.linspace(0.0, 1.0, n_frames):
            v_t = (1.0 - t) * input_data[i] + t * input_data[j]
            h = self._sigmoid(v_t @ weights + hidden_bias)
            v_rec = self._sigmoid(h @ weights.T + visible_bias)
            frame = self._pad_to_square(v_rec)[: side * side].reshape(side, side)

            fig, ax = plt.subplots(figsize=(2.4, 2.7), dpi=80)
            ax.imshow(frame, cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"t = {t:.2f}", fontsize=9)
            ax.axis("off")
            fig.tight_layout(pad=0.2)
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            plt.close(fig)
            images.append(Image.open(buf).convert("P"))

        buf = io.BytesIO()
        images[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=images[1:],
            duration=300,
            loop=0,
        )
        return base64.b64encode(buf.getvalue()).decode()

    def _pipeline_gif(
        self,
        input_data: np.ndarray,
        reconstructed_data: np.ndarray,
        activations: np.ndarray,
        n_samples: int = 2,
    ) -> str:
        """Animate the encoding/decoding pipeline: input -> hidden -> reconstruction.

        For each sample, three frames are shown in sequence: the original
        input, its hidden activation pattern, and the model's reconstruction.

        Parameters
        ----------
        input_data : `np.ndarray`
            Input samples of shape (n_samples, n_features).
        reconstructed_data : `np.ndarray`
            Model reconstructions of the same shape as `input_data`.
        activations : `np.ndarray`
            Hidden activations of shape (n_samples, n_hidden_units).
        n_samples : `int`, optional
            How many samples to run through the pipeline (default: 2).

        Returns
        -------
        gif_base64 : `str`
            Base64-encoded GIF image.
        """
        padded = self._pad_to_square(input_data[0])
        side = int(np.sqrt(padded.size))
        n_samples = min(n_samples, input_data.shape[0])

        def to_frame(arr):
            frame = np.zeros(side * side)
            frame[: min(arr.size, side * side)] = arr[: side * side]
            return frame.reshape(side, side)

        images = []
        for i in range(n_samples):
            for phase, arr, title in (
                ("Original", input_data[i], "Original input"),
                ("Hidden", activations[i], "Hidden activations"),
                ("Reconstructed", reconstructed_data[i], "Reconstruction"),
            ):
                frame = to_frame(arr)
                fig, ax = plt.subplots(figsize=(2.4, 2.7), dpi=80)
                ax.imshow(frame, cmap="gray" if phase != "Hidden" else "viridis", vmin=0)
                ax.set_title(f"Sample {i} {title}", fontsize=9)
                ax.axis("off")
                fig.tight_layout(pad=0.2)
                buf = io.BytesIO()
                fig.savefig(buf, format="png")
                plt.close(fig)
                images.append(Image.open(buf).convert("P"))

        buf = io.BytesIO()
        images[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=images[1:],
            duration=900,
            loop=0,
        )
        return base64.b64encode(buf.getvalue()).decode()

    def _cd_gif(
        self,
        v0: np.ndarray,
        weights: np.ndarray,
        visible_bias: np.ndarray,
        hidden_bias: np.ndarray,
        n_steps: int = 12,
        seed: int = 42,
    ) -> str:
        """Animate a contrastive-divergence chain starting from a data sample.

        Frame 0 shows the real sample v0; subsequent frames show v_k after k
        alternating Gibbs steps, illustrating how the chain moves from the
        data distribution toward the model distribution.

        Parameters
        ----------
        v0 : `np.ndarray`
            Starting visible state of shape (n_features,).
        weights : `np.ndarray`
            Weight matrix of shape (n_features, n_hidden_units).
        visible_bias : `np.ndarray`
            Visible biases of shape (n_features,).
        hidden_bias : `np.ndarray`
            Hidden biases of shape (n_hidden_units,).
        n_steps : `int`, optional
            Number of Gibbs steps to show (default: 12).
        seed : `int`, optional
            Seed for reproducible sampling (default: 42).

        Returns
        -------
        gif_base64 : `str`
            Base64-encoded GIF image.
        """
        rng = np.random.default_rng(seed)
        n_hidden = weights.shape[1]

        padded = self._pad_to_square(v0)
        side = int(np.sqrt(padded.size))

        images = []
        v = v0.astype(np.float32).copy()
        for k in range(n_steps + 1):
            frame = self._pad_to_square(v)[: side * side].reshape(side, side)
            fig, ax = plt.subplots(figsize=(2.4, 2.7), dpi=80)
            ax.imshow(frame, cmap="gray", vmin=0, vmax=1)
            ax.set_title("Data sample v0" if k == 0 else f"CD step {k}", fontsize=9)
            ax.axis("off")
            fig.tight_layout(pad=0.2)
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            plt.close(fig)
            images.append(Image.open(buf).convert("P"))

            if k < n_steps:
                h_prob = self._sigmoid(v @ weights + hidden_bias)
                h = (rng.random(n_hidden) < h_prob).astype(np.float32)
                v_prob = self._sigmoid(h @ weights.T + visible_bias)
                v = (rng.random(v.shape[0]) < v_prob).astype(np.float32)

        buf = io.BytesIO()
        images[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=images[1:],
            duration=350,
            loop=0,
        )
        return base64.b64encode(buf.getvalue()).decode()

    def _contribution_gif(
        self,
        input_data: np.ndarray,
        weights: np.ndarray,
        max_units: int = 24,
    ) -> str:
        """Animate which visible pixels drive each hidden unit's activation.

        For each hidden unit, the frame shows the positive part of its weight
        column (the excitatory template) masked by the pixels that are active
        in the sample the pixels actually contributing to its activation.

        Parameters
        ----------
        input_data : `np.ndarray`
            Input samples; the first one is used as the probe sample.
        weights : `np.ndarray`
            Weight matrix of shape (n_features, n_hidden_units).
        max_units : `int`, optional
            Maximum number of hidden units to display (default: 24).

        Returns
        -------
        gif_base64 : `str`
            Base64-encoded GIF image.
        """
        v = np.asarray(input_data[0], dtype=np.float64)
        n_features, n_hidden = weights.shape
        idx = np.linspace(0, n_hidden - 1, min(max_units, n_hidden)).astype(int)

        padded = self._pad_to_square(v)
        side = int(np.sqrt(padded.size))

        images = []
        for t in idx:
            drive = np.clip(weights[:, t], 0, None) * (v > 0.5)
            frame = self._pad_to_square(drive)[: side * side].reshape(side, side)
            n_active = int(np.sum(drive > 0))
            fig, ax = plt.subplots(figsize=(2.4, 2.7), dpi=80)
            ax.imshow(frame, cmap="hot")
            ax.set_title(f"Unit {t}: drive from {n_active} active pixel(s)", fontsize=9)
            ax.axis("off")
            fig.tight_layout(pad=0.2)
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            plt.close(fig)
            images.append(Image.open(buf).convert("P"))

        buf = io.BytesIO()
        images[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=images[1:],
            duration=500,
            loop=0,
        )
        return base64.b64encode(buf.getvalue()).decode()

    def generate(
        self,
        hidden_activations: np.ndarray,
        input_data: np.ndarray,
        filename: str = "rbm.html",
        num_samples: int = 8,
        reconstructed_data: Optional[np.ndarray] = None,
        weights: Optional[np.ndarray] = None,
        visible_bias: Optional[np.ndarray] = None,
        hidden_bias: Optional[np.ndarray] = None,
    ) -> None:
        """Generate an interactive HTML report with RBM insights.

        Parameters
        ----------
        hidden_activations : `np.ndarray`
            Hidden unit activations of shape (n_samples, n_hidden_units).
        input_data : `np.ndarray`
            Input data of shape (n_samples, n_features).
        filename : `str`, optional
            Output HTML filename (default: "rbm.html").
        num_samples : `int`, optional
            Number of samples to display in the report (default: 8).
        reconstructed_data : `np.ndarray`, optional
            Model reconstructions of shape (n_samples, n_features). When
            provided, each sample is shown next to its reconstruction and a
            reconstruction accuracy stat card is added.
        weights : `np.ndarray`, optional
            Weight matrix of shape (n_features, n_hidden_units). When
            provided, a learned-weights heatmap section is added.
        visible_bias : `np.ndarray`, optional
            Visible biases of shape (n_features,). Together with `weights`
            and `hidden_bias`, enables the Gibbs sampling GIF animation.
        hidden_bias : `np.ndarray`, optional
            Hidden biases of shape (n_hidden_units,).

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If inputs are invalid (empty, mismatched shapes, non-positive
            `num_samples`, or mismatched `reconstructed_data`/`weights`).
        """
        num_samples = self._validate_inputs(hidden_activations, input_data, num_samples)

        if reconstructed_data is not None and reconstructed_data.shape != input_data.shape:
            raise ValueError(
                "reconstructed_data must have the same shape as input_data: "
                f"{reconstructed_data.shape} vs {input_data.shape}."
            )
        if weights is not None and weights.ndim != 2:
            raise ValueError(f"weights must be 2D, got shape {weights.shape}.")

        # Replace NaN values in activations with 0 to avoid propagating errors
        activations_clean = np.nan_to_num(hidden_activations, nan=0.0)

        mean_act = np.mean(activations_clean, axis=0)
        sparsity = self._calc_sparsity(activations_clean)
        dead_units = int(np.sum(mean_act < 1e-2))

        recon_acc = None
        if reconstructed_data is not None:
            recon_bin = reconstructed_data >= 0.5
            input_bin = input_data >= 0.5
            recon_acc = float(np.mean(recon_bin == input_bin) * 100)

        fig_lifetime, ax = plt.subplots(figsize=(12, 3))
        ax.bar(range(len(mean_act)), mean_act, color=self.colors["primary"], alpha=0.7)
        ax.set_title("Mean Activity per Hidden Unit (Lifetime Activity)", fontsize=12)
        ax.set_xlabel("Unit Index")
        lifetime_base64 = self._get_base64(fig_lifetime)

        # Handle the single-sample correlation edge case
        if activations_clean.shape[0] > 1:
            fig_corr, ax = plt.subplots(figsize=(6, 5))
            corr = np.corrcoef(activations_clean.T)
            sns.heatmap(
                corr,
                cmap="RdBu_r",
                center=0,
                ax=ax,
                xticklabels=False,
                yticklabels=False,
            )
            ax.set_title("Hidden Unit Correlations", fontsize=12)
            corr_base64 = self._get_base64(fig_corr)
        else:
            # With a single sample, correlations are undefined; show a placeholder
            fig_corr, ax = plt.subplots(figsize=(6, 5))
            ax.text(
                0.5,
                0.5,
                "Not enough samples\nfor correlation analysis",
                ha="center",
                va="center",
                fontsize=12,
                color="#65676b",
            )
            ax.axis("off")
            corr_base64 = self._get_base64(fig_corr)

        weights_section = ""
        if weights is not None:
            fig_w, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(
                weights, cmap="RdBu_r", center=0, ax=ax, xticklabels=False, yticklabels=False
            )
            ax.set_title("Learned Weights (visible x hidden)", fontsize=12)
            weights_base64 = self._get_base64(fig_w)
            weights_section = f"""
            <div class="card" id="weights">
                <h2>Learned Weights</h2>
                <img src="data:image/png;base64,{weights_base64}" style="width:100%;">
            </div>"""

        gif_section = ""
        if (
            weights is not None
            and visible_bias is not None
            and hidden_bias is not None
            and weights.shape[0] == visible_bias.shape[0]
            and weights.shape[1] == hidden_bias.shape[0]
        ):
            gif_base64 = self._gibbs_gif(weights, visible_bias, hidden_bias)
            gif_section = f"""
            <div class="card" id="sampling">
                <h2>Generative Sampling (Gibbs Chain)</h2>
                <p style="color:#65676b; margin-top:-0.5rem;">
                    Each frame is one alternating Gibbs step: hidden units are drawn from
                    p(h|v), then visible units from p(v|h), starting from a random state.
                    The visible layer evolves toward patterns typical of the trained model.
                </p>
                <img src="data:image/gif;base64,{gif_base64}" style="max-width:320px; display:block; margin:0 auto;">
            </div>"""

        weights_flow_section = ""
        if weights is not None:
            flow_base64 = self._weights_gif(weights, activations_clean)
            weights_flow_section = f"""
            <div class="card" id="weight-flow">
                <h2>How Hidden Units Are Activated</h2>
                <p style="color:#65676b; margin-top:-0.5rem;">
                    Each frame shows the learned weight template of one hidden unit
                    (its column in W): red pixels are excitatory weights, blue ones
                    inhibitory. The title reports the unit's mean activation.
                </p>
                <img src="data:image/gif;base64,{flow_base64}" style="max-width:420px; display:block; margin:0 auto;">
            </div>"""

        traversal_section = ""
        if (
            weights is not None
            and visible_bias is not None
            and hidden_bias is not None
            and input_data.shape[0] >= 2
        ):
            traversal_base64 = self._traversal_gif(input_data, weights, visible_bias, hidden_bias)
            traversal_section = f"""
            <div class="card" id="traversal">
                <h2>Latent Space Traversal</h2>
                <p style="color:#65676b; margin-top:-0.5rem;">
                    The reconstruction morphs from one input sample to another as
                    the input is interpolated and passed through the learned
                    encoder/decoder a peek into the model's latent space.
                </p>
                <img src="data:image/gif;base64,{traversal_base64}" style="max-width:320px; display:block; margin:0 auto;">
            </div>"""

        pipeline_section = ""
        if reconstructed_data is not None and input_data.shape[0] >= 1:
            pipeline_base64 = self._pipeline_gif(input_data, reconstructed_data, activations_clean)
            pipeline_section = f"""
            <div class="card" id="pipeline">
                <h2>Encoding / Decoding Pipeline</h2>
                <p style="color:#65676b; margin-top:-0.5rem;">
                    For each sample: the original input is encoded into hidden
                    activations, then decoded back into a reconstruction.
                </p>
                <img src="data:image/gif;base64,{pipeline_base64}" style="max-width:320px; display:block; margin:0 auto;">
            </div>"""

        cd_section = ""
        if (
            weights is not None
            and visible_bias is not None
            and hidden_bias is not None
            and input_data.shape[0] >= 1
        ):
            cd_base64 = self._cd_gif(input_data[0], weights, visible_bias, hidden_bias)
            cd_section = f"""
            <div class="card" id="cd">
                <h2>Contrastive Divergence Chain</h2>
                <p style="color:#65676b; margin-top:-0.5rem;">
                    Starting from a real data sample (v0), successive Gibbs steps
                    move the visible state from the data distribution toward the
                    model distribution the mechanism behind CD training.
                </p>
                <img src="data:image/gif;base64,{cd_base64}" style="max-width:320px; display:block; margin:0 auto;">
            </div>"""

        contribution_section = ""
        if weights is not None and input_data.shape[0] >= 1:
            contribution_base64 = self._contribution_gif(input_data, weights)
            contribution_section = f"""
            <div class="card" id="contribution">
                <h2>Pixel Contribution per Hidden Unit</h2>
                <p style="color:#65676b; margin-top:-0.5rem;">
                    Bright pixels are those actively driving each hidden unit's
                    activation (positive weights on lit-up input features).
                </p>
                <img src="data:image/gif;base64,{contribution_base64}" style="max-width:420px; display:block; margin:0 auto;">
            </div>"""

        # Auto-generated key insights
        insights = []
        n_dead = int(np.sum(mean_act < 1e-2))
        if n_dead > 0:
            insights.append(
                f"⚠️ {n_dead} hidden unit(s) are essentially dead (mean activity "
                "&lt; 1%) consider fewer hidden units."
            )
        else:
            insights.append("✅ All hidden units are active no dead neurons.")
        insights.append(f"📊 Mean hidden sparsity: {sparsity:.1f}% of units active per sample.")
        if activations_clean.shape[0] > 1:
            offdiag = np.corrcoef(activations_clean.T)
            max_corr = float(np.max(offdiag[~np.eye(offdiag.shape[0], dtype=bool)]))
            if max_corr > 0.7:
                insights.append(
                    f"🔁 High feature redundancy detected (max off-diagonal correlation {max_corr:.2f})."
                )
        if recon_acc is not None:
            insights.append(f"🎯 Reconstruction accuracy: {recon_acc:.1f}% of features reproduced.")
        insights_html = "".join(f"<li>{text}</li>" for text in insights)
        insights_section = f"""
                <div class="card" id="insights">
                    <h2>Key Insights</h2>
                    <ul style="margin:0; padding-left:1.2rem; line-height:1.9;">{insights_html}</ul>
                </div>"""

        sample_html = ""
        with warnings.catch_warnings():
            # Suppress FutureWarnings emitted by plotly when embedding divs
            warnings.filterwarnings("ignore", category=FutureWarning)
            for i in range(num_samples):
                # Pad non-square samples to the nearest perfect square for display
                padded_sample = self._pad_to_square(input_data[i])
                side = int(np.sqrt(padded_sample.size))

                fig_in = go.Figure(
                    data=go.Heatmap(
                        z=padded_sample.reshape(side, side),
                        colorscale="gray",
                        showscale=False,
                    )
                )
                fig_in.update_layout(title="Original", height=250, margin=dict(t=30, b=0, l=0, r=0))
                in_div = plot(
                    fig_in, output_type="div", include_plotlyjs="cdn" if i == 0 else False
                )

                if reconstructed_data is not None:
                    padded_rec = self._pad_to_square(reconstructed_data[i])
                    fig_rec = go.Figure(
                        data=go.Heatmap(
                            z=padded_rec.reshape(side, side),
                            colorscale="gray",
                            showscale=False,
                        )
                    )
                    fig_rec.update_layout(
                        title="Reconstructed", height=250, margin=dict(t=30, b=0, l=0, r=0)
                    )
                    rec_div = plot(fig_rec, output_type="div", include_plotlyjs=False)
                else:
                    rec_div = ""

                fig_act = go.Figure(
                    data=go.Bar(y=activations_clean[i], marker_color=self.colors["primary"])
                )
                fig_act.update_layout(
                    title="Activations", height=250, margin=dict(t=30, b=0, l=0, r=0)
                )
                act_div = plot(fig_act, output_type="div", include_plotlyjs=False)

                active_units = int(np.sum(activations_clean[i] > 1e-2))
                on_pixels = int(np.sum(input_data[i] > 0.5))
                sample_html += f"""
                <div class="sample-card">
                    <div class="sample-head">
                        <span class="sample-title">Sample {i + 1}</span>
                        <span class="badge">{active_units} active units</span>
                        <span class="badge">{on_pixels} on pixels</span>
                    </div>
                    <div class="sample-grid">
                        {in_div}
                        {rec_div}
                        {act_div}
                    </div>
                </div>"""

        recon_stat = ""
        if recon_acc is not None:
            recon_stat = (
                '<div class="stat-card"><div class="stat-value">{:.1f}%</div>'
                '<div class="stat-label">Reconstruction Accuracy</div></div>'.format(recon_acc)
            )
        weights_nav = '<a href="#weights">Weights</a>' if weights is not None else ""
        sampling_nav = '<a href="#sampling">Sampling</a>' if gif_section else ""
        flow_nav = '<a href="#weight-flow">Activation Flow</a>' if weights_flow_section else ""
        traversal_nav = '<a href="#traversal">Traversal</a>' if traversal_section else ""
        pipeline_nav = '<a href="#pipeline">Pipeline</a>' if pipeline_section else ""
        cd_nav = '<a href="#cd">CD Chain</a>' if cd_section else ""
        contribution_nav = (
            '<a href="#contribution">Contribution</a>' if contribution_section else ""
        )
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

        html_template = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <title>RBM Insights Report</title>
            <style>
                :root {{ --primary: {self.colors['primary']}; --ink: #1c1e21; --muted: #65676b; }}
                * {{ box-sizing: border-box; }}
                body {{ font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; background: #f0f2f5; margin: 0; color: var(--ink); }}
                .navbar {{ background: #ffffff; padding: 0.9rem 2rem; box-shadow: 0 2px 4px rgba(0,0,0,0.08); display: flex; justify-content: space-between; align-items: center; position: sticky; top: 0; z-index: 1000; flex-wrap: wrap; gap: 0.5rem; }}
                .navbar .links a {{ color: var(--muted); text-decoration: none; margin-left: 1.2rem; font-size: 0.9rem; }}
                .navbar .links a:hover {{ color: var(--primary); }}
                .container {{ max-width: 1200px; margin: 2rem auto; padding: 0 1rem; }}
                .hero {{ background: linear-gradient(135deg, var(--primary), #4cc9f0); color: white; border-radius: 16px; padding: 2rem; margin-bottom: 2rem; }}
                .hero h1 {{ margin: 0 0 0.4rem; font-size: 1.8rem; }}
                .hero p {{ margin: 0; opacity: 0.9; }}
                .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; margin-bottom: 2rem; }}
                .stat-card {{ background: white; padding: 1.4rem; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); text-align: center; border-bottom: 4px solid var(--primary); }}
                .stat-value {{ font-size: 1.7rem; font-weight: bold; color: var(--primary); }}
                .stat-label {{ font-size: 0.8rem; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; margin-top: 0.3rem; }}
                .main-grid {{ display: grid; grid-template-columns: 2fr 1fr; gap: 1.5rem; margin-bottom: 2rem; }}
                .card {{ background: white; padding: 1.5rem; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); margin-bottom: 1.5rem; }}
                .sample-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }}
                .sample-card {{ background: white; margin-bottom: 1rem; padding: 1rem; border-radius: 12px; transition: transform 0.2s, box-shadow 0.2s; }}
                .sample-card:hover {{ transform: translateY(-3px); box-shadow: 0 5px 15px rgba(0,0,0,0.1); }}
                .sample-head {{ display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.6rem; flex-wrap: wrap; }}
                .sample-title {{ font-weight: 600; }}
                .badge {{ background: #eef1ff; color: var(--primary); font-size: 0.75rem; padding: 0.2rem 0.6rem; border-radius: 999px; }}
                h2 {{ font-weight: 600; margin: 0 0 1.2rem; }}
                .footer {{ text-align: center; color: var(--muted); font-size: 0.8rem; padding: 1rem 0 2rem; }}
                .grid-2col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-bottom: 1.5rem; }}
                .grid-2col .card {{ margin-bottom: 0; }}
                .grid-3col {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 1.5rem; margin-bottom: 1.5rem; }}
                .grid-3col .card {{ margin-bottom: 0; }}
                @media (max-width: 900px) {{ .main-grid, .sample-grid, .grid-2col, .grid-3col {{ grid-template-columns: 1fr; }} }}
            </style>
        </head>
        <body>
            <nav class="navbar">
                <span style="font-weight: bold; font-size: 1.2rem;">RBM Insights <span style="color:var(--primary);">Engine</span></span>
                <span class="links">
                    <a href="#overview">Overview</a>
                    <a href="#activity">Activity</a>
                    {weights_nav}
                    {sampling_nav}
                    {flow_nav}
                    {traversal_nav}
                    {pipeline_nav}
                    {cd_nav}
                    {contribution_nav}
                    <a href="#samples">Samples</a>
                </span>
            </nav>

            <div class="container">
                <div class="hero" id="overview">
                    <h1>RBM Insights Report</h1>
                    <p>{num_samples} samples processed &middot; {activations_clean.shape[1]} hidden units &middot; generated {timestamp}</p>
                </div>

                {insights_section}

                <div class="stats-grid">
                    <div class="stat-card"><div class="stat-value">{sparsity:.1f}%</div><div class="stat-label">Sparsity Rate</div></div>
                    <div class="stat-card"><div class="stat-value">{dead_units}</div><div class="stat-label">Dead Neurons (&lt;1%)</div></div>
                    <div class="stat-card"><div class="stat-value">{activations_clean.shape[1]}</div><div class="stat-label">Hidden Units</div></div>
                    <div class="stat-card"><div class="stat-value">{np.max(activations_clean):.2f}</div><div class="stat-label">Peak Activation</div></div>
                    {recon_stat}
                </div>

                <div class="main-grid" id="activity">
                    <div class="card">
                        <h2>Lifetime Activity Map</h2>
                        <img src="data:image/png;base64,{lifetime_base64}" style="width:100%;">
                    </div>
                    <div class="card">
                        <h2>Feature Redundancy</h2>
                        <img src="data:image/png;base64,{corr_base64}" style="width:100%;">
                    </div>
                </div>
                <div class="grid-2col">
                    {weights_section}
                    {gif_section}
                </div>
                {weights_flow_section}
                <div class="grid-3col">
                    {traversal_section}
                    {pipeline_section}
                    {cd_section}
                    {contribution_section}
                </div>

                <h2 id="samples">Individual Sample Inspection</h2>
                {sample_html}

                <div class="footer">Restricted Boltzmann Machine &middot; generated with restricted_boltzmann</div>
            </div>
        </body>
        </html>
        """

        output_path = os.path.join(self.folder_path, filename)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_template)
        try:
            print(f"🚀 Insight Report generated at: {output_path}")
        except UnicodeEncodeError:
            # Fallback for terminals that don't support emoji (e.g., cp1252 on Windows)
            print(f"Insight Report generated at: {output_path}")
