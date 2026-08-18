import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import (
    TensorDataset,
    DataLoader
)


# ============================================================
# 1. Sine + white Gaussian noise
# ============================================================

def sine_with_white_noise(
        fs,
        duration,
        frequency,
        phase,
        snr_db,
        amplitude=1.0,
        rng=None
):
    """
    Generate a sine wave with random phase
    and additive white Gaussian noise.
    """

    if rng is None:
        rng = np.random.default_rng()

    # --------------------------------------------------------
    # Time vector
    # --------------------------------------------------------

    t = np.arange(
        0,
        duration,
        1 / fs
    )

    # --------------------------------------------------------
    # Clean sine
    # --------------------------------------------------------

    clean_signal = amplitude * np.sin(
        2 * np.pi * frequency * t
        + phase
    )

    # --------------------------------------------------------
    # Signal power
    # --------------------------------------------------------

    signal_power = np.mean(
        clean_signal ** 2
    )

    # --------------------------------------------------------
    # SNR dB -> linear
    # --------------------------------------------------------

    snr_linear = 10 ** (
        snr_db / 10
    )

    # --------------------------------------------------------
    # Noise power
    # --------------------------------------------------------

    noise_power = (
        signal_power
        / snr_linear
    )

    noise_std = np.sqrt(
        noise_power
    )

    # --------------------------------------------------------
    # White Gaussian noise
    # --------------------------------------------------------

    noise = rng.normal(
        loc=0.0,
        scale=noise_std,
        size=len(t)
    )

    noisy_signal = (
        clean_signal + noise
    )

    return (
        t,
        clean_signal,
        noisy_signal
    )


# ============================================================
# 2. Block means
# ============================================================

def block_means(
        signal,
        window_size
):
    """
    Divide the signal into non-overlapping windows
    and calculate the mean of every window.
    """

    n_windows = (
        len(signal)
        // window_size
    )

    if n_windows == 0:

        raise ValueError(
            "window_size is larger than signal length."
        )

    # Remove remainder
    signal = signal[
        :n_windows * window_size
    ]

    windows = signal.reshape(
        n_windows,
        window_size
    )

    means = np.mean(
        windows,
        axis=1
    )

    return means


# ============================================================
# 3. Create dataset with RANDOM PHASE
# ============================================================

def create_sine_dataset(
        n_samples,
        fs,
        duration,
        min_frequency,
        max_frequency,
        amplitude,
        snr_db,
        mean_window_size,
        seed=0
):
    """
    Create dataset for frequency regression.

    For every sample:

        frequency ~ Uniform(min_frequency, max_frequency)

        phase ~ Uniform(0, 2*pi)

    Input:
        block means of noisy sine.

    Target:
        normalized sine frequency.
    """

    rng = np.random.default_rng(
        seed
    )

    X = []
    y = []

    for _ in range(n_samples):

        # ====================================================
        # Random frequency
        # ====================================================

        frequency = rng.uniform(
            min_frequency,
            max_frequency
        )

        # ====================================================
        # Random phase
        # ====================================================

        phase = rng.uniform(
            0,
            2 * np.pi
        )

        # ====================================================
        # Create noisy sine
        # ====================================================

        (
            _,
            _,
            noisy_signal
        ) = sine_with_white_noise(

            fs=fs,

            duration=duration,

            frequency=frequency,

            phase=phase,

            snr_db=snr_db,

            amplitude=amplitude,

            rng=rng
        )

        # ====================================================
        # Block means
        # ====================================================

        means = block_means(
            noisy_signal,
            mean_window_size
        )

        X.append(
            means
        )

        # ====================================================
        # Normalize target frequency to [0,1]
        # ====================================================

        normalized_frequency = (
            (frequency - min_frequency)
            /
            (max_frequency - min_frequency)
        )

        y.append(
            normalized_frequency
        )

    X = np.asarray(
        X,
        dtype=np.float32
    )

    y = np.asarray(
        y,
        dtype=np.float32
    )

    return X, y


# ============================================================
# 4. MLP
# ============================================================

class SineFrequencyMLP(nn.Module):

    def __init__(
            self,
            input_size
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                input_size,
                128
            ),

            nn.ReLU(),

            nn.Linear(
                128,
                64
            ),

            nn.ReLU(),

            nn.Linear(
                64,
                32
            ),

            nn.ReLU(),

            nn.Linear(
                32,
                1
            )
        )

    def forward(
            self,
            x
    ):

        output = self.network(
            x
        )

        return output.squeeze(1)


# ============================================================
# 5. Training
# ============================================================

def train_model(
        model,
        train_loader,
        val_loader,
        epochs=50,
        learning_rate=1e-3
):

    criterion = nn.L1Loss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    train_losses = []
    val_losses = []

    for epoch in range(epochs):

        # ====================================================
        # TRAIN
        # ====================================================

        model.train()

        total_train_loss = 0.0

        for (
            X_batch,
            y_batch
        ) in train_loader:

            optimizer.zero_grad()

            predictions = model(
                X_batch
            )

            loss = criterion(
                predictions,
                y_batch
            )

            loss.backward()

            optimizer.step()

            total_train_loss += (
                loss.item()
                * len(X_batch)
            )

        train_loss = (
            total_train_loss
            /
            len(train_loader.dataset)
        )

        # ====================================================
        # VALIDATION
        # ====================================================

        model.eval()

        total_val_loss = 0.0

        with torch.no_grad():

            for (
                X_batch,
                y_batch
            ) in val_loader:

                predictions = model(
                    X_batch
                )

                loss = criterion(
                    predictions,
                    y_batch
                )

                total_val_loss += (
                    loss.item()
                    * len(X_batch)
                )

        val_loss = (
            total_val_loss
            /
            len(val_loader.dataset)
        )

        train_losses.append(
            train_loss
        )

        val_losses.append(
            val_loss
        )

        if (
            epoch == 0
            or (epoch + 1) % 10 == 0
        ):

            print(
                f"Epoch {epoch + 1:3d}/{epochs} | "
                f"Train MAE = {train_loss:.6f} | "
                f"Val MAE = {val_loss:.6f}"
            )

    return (
        train_losses,
        val_losses
    )


# ============================================================
# 6. Convert normalized prediction back to Hz
# ============================================================

def denormalize_frequency(
        value,
        min_frequency,
        max_frequency
):

    return (
        value
        * (
            max_frequency
            - min_frequency
        )
        + min_frequency
    )


# ============================================================
# 7. Evaluate model
# ============================================================

def evaluate_model(
        model,
        X_test,
        y_test,
        min_frequency,
        max_frequency
):

    model.eval()

    X_tensor = torch.tensor(
        X_test,
        dtype=torch.float32
    )

    with torch.no_grad():

        normalized_predictions = (
            model(
                X_tensor
            ).numpy()
        )

    # ========================================================
    # Convert prediction to Hz
    # ========================================================

    predicted_frequencies = (
        denormalize_frequency(
            normalized_predictions,
            min_frequency,
            max_frequency
        )
    )

    true_frequencies = (
        denormalize_frequency(
            y_test,
            min_frequency,
            max_frequency
        )
    )

    # ========================================================
    # Absolute errors
    # ========================================================

    errors = np.abs(
        predicted_frequencies
        - true_frequencies
    )

    return (
        predicted_frequencies,
        true_frequencies,
        errors
    )


# ============================================================
# 8. Run experiment for many SNR values
# ============================================================

def run_snr_experiment(
        snr_values,
        fs,
        duration,
        min_frequency,
        max_frequency,
        amplitude,
        mean_window_size,
        n_train,
        n_val,
        n_test,
        batch_size,
        epochs,
        learning_rate,
        random_seed=42
):

    mean_errors_hz = []

    median_errors_hz = []

    max_errors_hz = []

    for i, snr_db in enumerate(
            snr_values
    ):

        print("\n")
        print("=" * 70)

        print(
            f"STARTING RANDOM-PHASE EXPERIMENT "
            f"FOR SNR = {snr_db} dB"
        )

        print("=" * 70)

        # ====================================================
        # Reproducibility
        # ====================================================

        np.random.seed(
            random_seed + i
        )

        torch.manual_seed(
            random_seed + i
        )

        # ====================================================
        # TRAINING DATA
        # ====================================================

        print(
            "Creating training data..."
        )

        X_train, y_train = create_sine_dataset(

            n_samples=n_train,

            fs=fs,

            duration=duration,

            min_frequency=
            min_frequency,

            max_frequency=
            max_frequency,

            amplitude=amplitude,

            snr_db=snr_db,

            mean_window_size=
            mean_window_size,

            seed=1000 + i
        )

        # ====================================================
        # VALIDATION DATA
        # ====================================================

        print(
            "Creating validation data..."
        )

        X_val, y_val = create_sine_dataset(

            n_samples=n_val,

            fs=fs,

            duration=duration,

            min_frequency=
            min_frequency,

            max_frequency=
            max_frequency,

            amplitude=amplitude,

            snr_db=snr_db,

            mean_window_size=
            mean_window_size,

            seed=2000 + i
        )

        # ====================================================
        # TEST DATA
        # ====================================================

        print(
            "Creating test data..."
        )

        X_test, y_test = create_sine_dataset(

            n_samples=n_test,

            fs=fs,

            duration=duration,

            min_frequency=
            min_frequency,

            max_frequency=
            max_frequency,

            amplitude=amplitude,

            snr_db=snr_db,

            mean_window_size=
            mean_window_size,

            seed=3000 + i
        )

        print("\nDataset shapes:")

        print(
            "X_train:",
            X_train.shape
        )

        print(
            "X_val:",
            X_val.shape
        )

        print(
            "X_test:",
            X_test.shape
        )

        # ====================================================
        # Convert to PyTorch tensors
        # ====================================================

        X_train_tensor = torch.tensor(
            X_train,
            dtype=torch.float32
        )

        y_train_tensor = torch.tensor(
            y_train,
            dtype=torch.float32
        )

        X_val_tensor = torch.tensor(
            X_val,
            dtype=torch.float32
        )

        y_val_tensor = torch.tensor(
            y_val,
            dtype=torch.float32
        )

        # ====================================================
        # Dataset objects
        # ====================================================

        train_dataset = TensorDataset(
            X_train_tensor,
            y_train_tensor
        )

        val_dataset = TensorDataset(
            X_val_tensor,
            y_val_tensor
        )

        # ====================================================
        # DataLoaders
        # ====================================================

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False
        )

        # ====================================================
        # NEW NETWORK FOR EVERY SNR
        # ====================================================

        input_size = (
            X_train.shape[1]
        )

        print(
            "\nMLP input size =",
            input_size
        )

        model = SineFrequencyMLP(
            input_size=input_size
        )

        print("\nModel:")

        print(
            model
        )

        # ====================================================
        # TRAIN
        # ====================================================

        print(
            f"\nTraining MLP for "
            f"SNR = {snr_db} dB...\n"
        )

        (
            train_losses,
            val_losses
        ) = train_model(

            model=model,

            train_loader=train_loader,

            val_loader=val_loader,

            epochs=epochs,

            learning_rate=
            learning_rate
        )

        # ====================================================
        # TEST
        # ====================================================

        (
            predicted_frequencies,
            true_frequencies,
            errors
        ) = evaluate_model(

            model=model,

            X_test=X_test,

            y_test=y_test,

            min_frequency=
            min_frequency,

            max_frequency=
            max_frequency
        )

        # ====================================================
        # Statistics
        # ====================================================

        mean_error = np.mean(
            errors
        )

        median_error = np.median(
            errors
        )

        max_error = np.max(
            errors
        )

        mean_errors_hz.append(
            mean_error
        )

        median_errors_hz.append(
            median_error
        )

        max_errors_hz.append(
            max_error
        )

        print("\n")
        print("-" * 60)

        print(
            f"SNR = {snr_db:.1f} dB"
        )

        print(
            f"Mean absolute error   = "
            f"{mean_error:.4f} Hz"
        )

        print(
            f"Median absolute error = "
            f"{median_error:.4f} Hz"
        )

        print(
            f"Maximum error         = "
            f"{max_error:.4f} Hz"
        )

        print("-" * 60)

    return (
        np.asarray(
            mean_errors_hz
        ),

        np.asarray(
            median_errors_hz
        ),

        np.asarray(
            max_errors_hz
        )
    )


# ============================================================
# 9. MAIN
# ============================================================

if __name__ == "__main__":

    # ========================================================
    # SIGNAL PARAMETERS
    # ========================================================

    FS = 2000

    DURATION = 1.0

    AMPLITUDE = 1.0

    # ========================================================
    # FREQUENCY RANGE
    # ========================================================

    MIN_FREQUENCY = 5.0

    MAX_FREQUENCY = 50.0

    # ========================================================
    # BLOCK MEAN PARAMETERS
    # ========================================================

    MEAN_WINDOW_SIZE = 10

    # FS = 2000 Hz
    #
    # Window = 10 samples
    #
    # Window duration:
    #
    # 10 / 2000 = 0.005 sec
    #
    # Number of block means:
    #
    # 2000 / 10 = 200

    # ========================================================
    # DATASET PARAMETERS
    # ========================================================

    N_TRAIN = 5000

    N_VAL = 1000

    N_TEST = 1000

    # ========================================================
    # TRAINING PARAMETERS
    # ========================================================

    BATCH_SIZE = 128

    EPOCHS = 50

    LEARNING_RATE = 0.001

    RANDOM_SEED = 42

    # ========================================================
    # SNR VALUES
    # ========================================================

    SNR_VALUES = np.array([
        20,
        15,
        10,
        5,
        0,
        -5,
        -10,
        -15,
        -20
    ])

    # ========================================================
    # RUN EXPERIMENT
    # ========================================================

    (
        mean_errors_hz,
        median_errors_hz,
        max_errors_hz
    ) = run_snr_experiment(

        snr_values=
        SNR_VALUES,

        fs=
        FS,

        duration=
        DURATION,

        min_frequency=
        MIN_FREQUENCY,

        max_frequency=
        MAX_FREQUENCY,

        amplitude=
        AMPLITUDE,

        mean_window_size=
        MEAN_WINDOW_SIZE,

        n_train=
        N_TRAIN,

        n_val=
        N_VAL,

        n_test=
        N_TEST,

        batch_size=
        BATCH_SIZE,

        epochs=
        EPOCHS,

        learning_rate=
        LEARNING_RATE,

        random_seed=
        RANDOM_SEED
    )

    # ========================================================
    # PRINT FINAL RESULTS
    # ========================================================

    print("\n")
    print("=" * 80)

    print(
        "FINAL RANDOM-PHASE SNR RESULTS"
    )

    print("=" * 80)

    for (
        snr,
        mean_error,
        median_error,
        max_error
    ) in zip(

        SNR_VALUES,

        mean_errors_hz,

        median_errors_hz,

        max_errors_hz
    ):

        print(

            f"SNR = {snr:6.1f} dB | "

            f"Mean = "
            f"{mean_error:8.4f} Hz | "

            f"Median = "
            f"{median_error:8.4f} Hz | "

            f"Max = "
            f"{max_error:8.4f} Hz"
        )

    # ========================================================
    # GRAPH 1:
    # Mean absolute error vs SNR
    # ========================================================

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        SNR_VALUES,
        mean_errors_hz,
        marker="o",
        linewidth=2
    )

    plt.xlabel(
        "SNR [dB]"
    )

    plt.ylabel(
        "Mean Absolute Frequency Error [Hz]"
    )

    plt.title(
        "MLP Frequency Error vs SNR - Random Phase"
    )

    plt.grid(
        True
    )

    for snr, error in zip(
            SNR_VALUES,
            mean_errors_hz
    ):

        plt.annotate(

            f"{error:.3f} Hz",

            xy=(
                snr,
                error
            ),

            xytext=(
                0,
                10
            ),

            textcoords=
            "offset points",

            ha="center"
        )

    plt.tight_layout()

    plt.show()

    # ========================================================
    # GRAPH 2:
    # Mean and median
    # ========================================================

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        SNR_VALUES,
        mean_errors_hz,
        marker="o",
        label="Mean error"
    )

    plt.plot(
        SNR_VALUES,
        median_errors_hz,
        marker="s",
        label="Median error"
    )

    plt.xlabel(
        "SNR [dB]"
    )

    plt.ylabel(
        "Absolute Frequency Error [Hz]"
    )

    plt.title(
        "Mean and Median Error vs SNR - Random Phase"
    )

    plt.grid()

    plt.legend()

    plt.tight_layout()

    plt.show()

    # ========================================================
    # GRAPH 3:
    # Maximum error
    # ========================================================

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        SNR_VALUES,
        max_errors_hz,
        marker="o"
    )

    plt.xlabel(
        "SNR [dB]"
    )

    plt.ylabel(
        "Maximum Absolute Frequency Error [Hz]"
    )

    plt.title(
        "Maximum Frequency Error vs SNR - Random Phase"
    )

    plt.grid()

    plt.tight_layout()

    plt.show()