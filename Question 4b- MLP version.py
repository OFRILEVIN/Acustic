import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import (
    TensorDataset,
    DataLoader
)


# ============================================================
# 1. Create sine + white Gaussian noise
# ============================================================

def sine_with_white_noise(
        fs,
        duration,
        frequency,
        snr_db,
        amplitude=1.0,
        phase=0.0,
        rng=None
):
    """
    Create a sine wave with additive white Gaussian noise.

    Parameters
    ----------
    fs : float
        Sampling frequency [Hz].

    duration : float
        Signal duration [seconds].

    frequency : float
        Sine frequency [Hz].

    snr_db : float
        Desired SNR [dB].

    amplitude : float
        Sine amplitude.

    phase : float
        Sine phase [radians].
        For the first experiment we keep phase = 0.

    rng : np.random.Generator or None
        Random generator.

    Returns
    -------
    t : ndarray
        Time vector.

    clean_signal : ndarray
        Clean sine.

    noisy_signal : ndarray
        Sine + white noise.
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
        signal_power / snr_linear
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
    Divide signal into non-overlapping blocks and return
    the average value of each block.
    """

    n_windows = (
        len(signal)
        // window_size
    )

    # Remove samples that do not fit into a complete block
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
# 3. Create dataset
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
        phase=0.0,
        seed=0
):
    """
    Create dataset for sine-frequency regression.

    Input:
        block means of noisy sine.

    Target:
        normalized sine frequency.

    Phase is fixed.
    """

    rng = np.random.default_rng(
        seed
    )

    X = []
    y = []

    for _ in range(n_samples):

        # ----------------------------------------------------
        # Random frequency
        # ----------------------------------------------------

        frequency = rng.uniform(
            min_frequency,
            max_frequency
        )

        # ----------------------------------------------------
        # Create noisy sine
        # ----------------------------------------------------

        (
            _,
            _,
            noisy_signal
        ) = sine_with_white_noise(

            fs=fs,
            duration=duration,

            frequency=frequency,

            snr_db=snr_db,

            amplitude=amplitude,

            phase=phase,

            rng=rng
        )

        # ----------------------------------------------------
        # Calculate block averages
        # ----------------------------------------------------

        means = block_means(
            noisy_signal,
            mean_window_size
        )

        X.append(
            means
        )

        # ----------------------------------------------------
        # Normalize target frequency to [0,1]
        # ----------------------------------------------------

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
        epochs=100,
        learning_rate=1e-3
):

    # Frequency regression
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

        for X_batch, y_batch in train_loader:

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

            for X_batch, y_batch in val_loader:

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
                f"Train loss = {train_loss:.6f} | "
                f"Val loss = {val_loss:.6f}"
            )

    return (
        train_losses,
        val_losses
    )


# ============================================================
# 6. Convert normalized prediction back to Hz
# ============================================================

def denormalize_frequency(
        normalized_frequency,
        min_frequency,
        max_frequency
):

    return (
        normalized_frequency
        * (max_frequency - min_frequency)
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

        normalized_predictions = model(
            X_tensor
        ).numpy()

    # --------------------------------------------------------
    # Back to Hz
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Absolute error
    # --------------------------------------------------------

    errors = np.abs(
        predicted_frequencies
        - true_frequencies
    )

    print("\n")
    print("=" * 50)

    print(
        "MLP TEST RESULTS"
    )

    print("=" * 50)

    print(
        f"Mean absolute error   = "
        f"{np.mean(errors):.4f} Hz"
    )

    print(
        f"Median absolute error = "
        f"{np.median(errors):.4f} Hz"
    )

    print(
        f"Maximum error         = "
        f"{np.max(errors):.4f} Hz"
    )

    print("=" * 50)

    return (
        predicted_frequencies,
        true_frequencies,
        errors
    )


# ============================================================
# 8. Plot training
# ============================================================

def plot_losses(
        train_losses,
        val_losses
):

    plt.figure(
        figsize=(9, 5)
    )

    plt.plot(
        train_losses,
        label="Train"
    )

    plt.plot(
        val_losses,
        label="Validation"
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "L1 Loss"
    )

    plt.title(
        "Training and Validation Loss"
    )

    plt.grid()

    plt.legend()

    plt.show()


# ============================================================
# 9. Plot predicted vs true frequency
# ============================================================

def plot_predictions(
        predicted_frequencies,
        true_frequencies,
        min_frequency,
        max_frequency
):

    plt.figure(
        figsize=(7, 7)
    )

    plt.scatter(
        true_frequencies,
        predicted_frequencies,
        alpha=0.4
    )

    # Perfect prediction line
    plt.plot(
        [min_frequency, max_frequency],
        [min_frequency, max_frequency],
        linestyle="--"
    )

    plt.xlabel(
        "True Frequency [Hz]"
    )

    plt.ylabel(
        "Predicted Frequency [Hz]"
    )

    plt.title(
        "MLP: True Frequency vs Predicted Frequency"
    )

    plt.grid()

    plt.show()


# ============================================================
# 10. Plot error histogram
# ============================================================

def plot_error_histogram(
        errors
):

    plt.figure(
        figsize=(9, 5)
    )

    plt.hist(
        errors,
        bins=50
    )

    plt.xlabel(
        "Absolute Frequency Error [Hz]"
    )

    plt.ylabel(
        "Number of Test Samples"
    )

    plt.title(
        "MLP Frequency Estimation Error"
    )

    plt.grid()

    plt.show()


# ============================================================
# 11. Plot individual example
# ============================================================

def plot_example(
        model,
        fs,
        duration,
        frequency,
        snr_db,
        amplitude,
        mean_window_size,
        min_frequency,
        max_frequency,
        phase=0.0,
        seed=100
):

    rng = np.random.default_rng(
        seed
    )

    (
        t,
        clean_signal,
        noisy_signal
    ) = sine_with_white_noise(

        fs=fs,
        duration=duration,

        frequency=frequency,

        snr_db=snr_db,

        amplitude=amplitude,

        phase=phase,

        rng=rng
    )

    means = block_means(
        noisy_signal,
        mean_window_size
    )

    # --------------------------------------------------------
    # MLP prediction
    # --------------------------------------------------------

    X_tensor = torch.tensor(
        means,
        dtype=torch.float32
    ).unsqueeze(0)

    model.eval()

    with torch.no_grad():

        normalized_prediction = (
            model(X_tensor).item()
        )

    predicted_frequency = (
        denormalize_frequency(
            normalized_prediction,
            min_frequency,
            max_frequency
        )
    )

    print("\nExample")

    print(
        f"True frequency      = "
        f"{frequency:.4f} Hz"
    )

    print(
        f"Predicted frequency = "
        f"{predicted_frequency:.4f} Hz"
    )

    print(
        f"Absolute error      = "
        f"{abs(predicted_frequency-frequency):.4f} Hz"
    )

    # ========================================================
    # Original signal
    # ========================================================

    plt.figure(
        figsize=(11, 5)
    )

    plt.plot(
        t,
        noisy_signal,
        alpha=0.4,
        label="Noisy sine"
    )

    plt.plot(
        t,
        clean_signal,
        linewidth=2,
        label="Clean sine"
    )

    plt.xlabel(
        "Time [s]"
    )

    plt.ylabel(
        "Amplitude"
    )

    plt.title(
        f"True f = {frequency:.2f} Hz, "
        f"Predicted f = {predicted_frequency:.2f} Hz, "
        f"SNR = {snr_db} dB"
    )

    plt.grid()

    plt.legend()

    plt.show()

    # ========================================================
    # Actual MLP input
    # ========================================================

    block_times = (
        (
            np.arange(len(means))
            * mean_window_size
            + mean_window_size / 2
        )
        / fs
    )

    plt.figure(
        figsize=(11, 4)
    )

    plt.plot(
        block_times,
        means,
        marker="o",
        markersize=3
    )

    plt.xlabel(
        "Time [s]"
    )

    plt.ylabel(
        "Block Mean"
    )

    plt.title(
        "Actual MLP Input: Block Means"
    )

    plt.grid()

    plt.show()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # ========================================================
    # Signal parameters
    # ========================================================

    FS = 2000

    DURATION = 1.0

    AMPLITUDE = 1.0

    # IMPORTANT:
    # Phase is fixed at zero in this first experiment.
    PHASE = 0.0

    # ========================================================
    # Frequency range
    # ========================================================

    MIN_FREQUENCY = 5.0

    MAX_FREQUENCY = 50.0

    # ========================================================
    # Noise
    # ========================================================

    SNR_DB = -5

    # ========================================================
    # Block averaging
    # ========================================================

    MEAN_WINDOW_SIZE = 10

    # This means:
    #
    # window duration =
    # MEAN_WINDOW_SIZE / FS
    #
    # = 10 / 2000
    # = 0.005 seconds

    # ========================================================
    # Dataset
    # ========================================================

    N_TRAIN = 10000

    N_VAL = 2000

    N_TEST = 2000

    # ========================================================
    # Training
    # ========================================================

    BATCH_SIZE = 128

    EPOCHS = 100

    LEARNING_RATE = 0.001

    RANDOM_SEED = 42

    np.random.seed(
        RANDOM_SEED
    )

    torch.manual_seed(
        RANDOM_SEED
    )

    # ========================================================
    # CREATE DATA
    # ========================================================

    print(
        "Creating training data..."
    )

    X_train, y_train = (
        create_sine_dataset(

            n_samples=N_TRAIN,

            fs=FS,

            duration=DURATION,

            min_frequency=
            MIN_FREQUENCY,

            max_frequency=
            MAX_FREQUENCY,

            amplitude=AMPLITUDE,

            snr_db=SNR_DB,

            mean_window_size=
            MEAN_WINDOW_SIZE,

            phase=PHASE,

            seed=1
        )
    )

    print(
        "Creating validation data..."
    )

    X_val, y_val = (
        create_sine_dataset(

            n_samples=N_VAL,

            fs=FS,

            duration=DURATION,

            min_frequency=
            MIN_FREQUENCY,

            max_frequency=
            MAX_FREQUENCY,

            amplitude=AMPLITUDE,

            snr_db=SNR_DB,

            mean_window_size=
            MEAN_WINDOW_SIZE,

            phase=PHASE,

            seed=2
        )
    )

    print(
        "Creating test data..."
    )

    X_test, y_test = (
        create_sine_dataset(

            n_samples=N_TEST,

            fs=FS,

            duration=DURATION,

            min_frequency=
            MIN_FREQUENCY,

            max_frequency=
            MAX_FREQUENCY,

            amplitude=AMPLITUDE,

            snr_db=SNR_DB,

            mean_window_size=
            MEAN_WINDOW_SIZE,

            phase=PHASE,

            seed=3
        )
    )

    print("\nDataset shapes:")

    print(
        "X_train:",
        X_train.shape
    )

    print(
        "y_train:",
        y_train.shape
    )

    print(
        "X_val:",
        X_val.shape
    )

    print(
        "X_test:",
        X_test.shape
    )

    # ========================================================
    # Tensor conversion
    # ========================================================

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

    # ========================================================
    # DataLoaders
    # ========================================================

    train_dataset = TensorDataset(
        X_train_tensor,
        y_train_tensor
    )

    val_dataset = TensorDataset(
        X_val_tensor,
        y_val_tensor
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # ========================================================
    # Model
    # ========================================================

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

    # ========================================================
    # Train
    # ========================================================

    print(
        "\nStarting training...\n"
    )

    (
        train_losses,
        val_losses
    ) = train_model(

        model=model,

        train_loader=train_loader,

        val_loader=val_loader,

        epochs=EPOCHS,

        learning_rate=
        LEARNING_RATE
    )

    # ========================================================
    # Test
    # ========================================================

    (
        predicted_frequencies,
        true_frequencies,
        errors
    ) = evaluate_model(

        model=model,

        X_test=X_test,

        y_test=y_test,

        min_frequency=
        MIN_FREQUENCY,

        max_frequency=
        MAX_FREQUENCY
    )

    # ========================================================
    # Graphs
    # ========================================================

    plot_losses(
        train_losses,
        val_losses
    )

    plot_predictions(
        predicted_frequencies,
        true_frequencies,
        MIN_FREQUENCY,
        MAX_FREQUENCY
    )

    plot_error_histogram(
        errors
    )

    # ========================================================
    # Individual examples
    # ========================================================

    plot_example(

        model=model,

        fs=FS,

        duration=DURATION,

        frequency=10,

        snr_db=SNR_DB,

        amplitude=AMPLITUDE,

        mean_window_size=
        MEAN_WINDOW_SIZE,

        min_frequency=
        MIN_FREQUENCY,

        max_frequency=
        MAX_FREQUENCY,

        phase=PHASE,

        seed=100
    )

    plot_example(

        model=model,

        fs=FS,

        duration=DURATION,

        frequency=25,

        snr_db=SNR_DB,

        amplitude=AMPLITUDE,

        mean_window_size=
        MEAN_WINDOW_SIZE,

        min_frequency=
        MIN_FREQUENCY,

        max_frequency=
        MAX_FREQUENCY,

        phase=PHASE,

        seed=101
    )

    plot_example(

        model=model,

        fs=FS,

        duration=DURATION,

        frequency=45,

        snr_db=SNR_DB,

        amplitude=AMPLITUDE,

        mean_window_size=
        MEAN_WINDOW_SIZE,

        min_frequency=
        MIN_FREQUENCY,

        max_frequency=
        MAX_FREQUENCY,

        phase=PHASE,

        seed=102
    )