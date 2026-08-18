import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# 1. Gaussian + white noise
# ============================================================

def gaussian_with_white_noise(
        fs,
        duration,
        center,
        sigma=0.1,
        amplitude=1.0,
        snr_db=-5,
        rng=None
):
    """
    Create a Gaussian pulse with additive white Gaussian noise.
    """

    if rng is None:
        rng = np.random.default_rng()

    t = np.arange(0, duration, 1 / fs)

    # Clean Gaussian
    gaussian = amplitude * np.exp(
        -(t - center) ** 2 / (2 * sigma ** 2)
    )

    # Signal power
    signal_power = np.mean(gaussian ** 2)

    # Desired noise power according to SNR
    noise_power = signal_power / (10 ** (snr_db / 10))

    noise_std = np.sqrt(noise_power)

    noise = rng.normal(
        loc=0.0,
        scale=noise_std,
        size=len(t)
    )

    noisy_signal = gaussian + noise

    return t, gaussian, noisy_signal


# ============================================================
# 2. Block means
# ============================================================

def block_means(signal, window_size):
    """
    Divide signal into non-overlapping windows and calculate
    the mean of each window.
    """

    n_windows = len(signal) // window_size

    signal = signal[:n_windows * window_size]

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

def create_dataset(
        n_samples,
        fs,
        duration,
        sigma,
        amplitude,
        snr_db,
        mean_window_size,
        seed=0
):
    """
    Create dataset for MLP.

    Input:
        block means of noisy Gaussian.

    Target:
        normalized Gaussian center.
    """

    rng = np.random.default_rng(seed)

    X = []
    y = []

    min_center = 3 * sigma
    max_center = duration - 3 * sigma

    for _ in range(n_samples):

        # Random peak location
        center = rng.uniform(
            min_center,
            max_center
        )

        _, _, noisy_signal = gaussian_with_white_noise(
            fs=fs,
            duration=duration,
            center=center,
            sigma=sigma,
            amplitude=amplitude,
            snr_db=snr_db,
            rng=rng
        )

        means = block_means(
            noisy_signal,
            mean_window_size
        )

        X.append(means)

        # Normalize target
        y.append(center / duration)

    X = np.array(
        X,
        dtype=np.float32
    )

    y = np.array(
        y,
        dtype=np.float32
    )

    return X, y


# ============================================================
# 4. MLP
# ============================================================

class GaussianPeakMLP(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):

        output = self.network(x)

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

    criterion = nn.L1Loss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    train_losses = []
    val_losses = []

    for epoch in range(epochs):

        # -------------------------
        # TRAIN
        # -------------------------

        model.train()

        total_train_loss = 0

        for X_batch, y_batch in train_loader:

            optimizer.zero_grad()

            predictions = model(X_batch)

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
            / len(train_loader.dataset)
        )

        # -------------------------
        # VALIDATION
        # -------------------------

        model.eval()

        total_val_loss = 0

        with torch.no_grad():

            for X_batch, y_batch in val_loader:

                predictions = model(X_batch)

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
            / len(val_loader.dataset)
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

    return train_losses, val_losses


# ============================================================
# 6. Evaluate MLP
# ============================================================

def evaluate_model(
        model,
        X_test,
        y_test,
        duration
):

    model.eval()

    X_tensor = torch.tensor(
        X_test,
        dtype=torch.float32
    )

    with torch.no_grad():

        predictions = model(
            X_tensor
        ).numpy()

    # Convert normalized values back to seconds
    predicted_centers = (
        predictions * duration
    )

    true_centers = (
        y_test * duration
    )

    errors = np.abs(
        predicted_centers
        - true_centers
    )

    print("\n==============================")
    print("MLP TEST RESULTS")
    print("==============================")

    print(
        f"Mean absolute error: "
        f"{np.mean(errors):.6f} sec"
    )

    print(
        f"Mean absolute error: "
        f"{1000 * np.mean(errors):.3f} ms"
    )

    print(
        f"Median absolute error: "
        f"{1000 * np.median(errors):.3f} ms"
    )

    print(
        f"Maximum error: "
        f"{1000 * np.max(errors):.3f} ms"
    )

    return (
        predicted_centers,
        true_centers,
        errors
    )


# ============================================================
# 7. Plot training losses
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

    plt.xlabel("Epoch")
    plt.ylabel("L1 Loss")
    plt.title(
        "Training and Validation Loss"
    )

    plt.grid()
    plt.legend()

    plt.show()


# ============================================================
# 8. Plot example predictions
# ============================================================

def plot_examples(
        model,
        n_examples,
        fs,
        duration,
        sigma,
        amplitude,
        snr_db,
        mean_window_size,
        seed=100
):

    rng = np.random.default_rng(seed)

    model.eval()

    for example_number in range(n_examples):

        center = rng.uniform(
            3 * sigma,
            duration - 3 * sigma
        )

        (
            t,
            gaussian,
            noisy_signal
        ) = gaussian_with_white_noise(
            fs=fs,
            duration=duration,
            center=center,
            sigma=sigma,
            amplitude=amplitude,
            snr_db=snr_db,
            rng=rng
        )

        means = block_means(
            noisy_signal,
            mean_window_size
        )

        X_tensor = torch.tensor(
            means,
            dtype=torch.float32
        ).unsqueeze(0)

        with torch.no_grad():

            prediction = model(
                X_tensor
            ).item()

        predicted_center = (
            prediction * duration
        )

        error = abs(
            center - predicted_center
        )

        print(
            f"\nExample {example_number + 1}"
        )

        print(
            f"True peak      = "
            f"{center:.4f} sec"
        )

        print(
            f"Predicted peak = "
            f"{predicted_center:.4f} sec"
        )

        print(
            f"Error          = "
            f"{1000 * error:.2f} ms"
        )

        # -----------------------------------
        # Plot noisy signal + Gaussian
        # -----------------------------------

        plt.figure(
            figsize=(11, 5)
        )

        plt.plot(
            t,
            noisy_signal,
            label="Noisy signal",
            alpha=0.5
        )

        plt.plot(
            t,
            gaussian,
            label="Clean Gaussian",
            linewidth=2
        )

        plt.axvline(
            center,
            linestyle="--",
            label="True peak"
        )

        plt.axvline(
            predicted_center,
            linestyle="--",
            label="MLP prediction"
        )

        plt.xlabel("Time [sec]")
        plt.ylabel("Amplitude")

        plt.title(
            f"SNR = {snr_db} dB"
        )

        plt.legend()
        plt.grid()

        plt.show()

        # -----------------------------------
        # Plot the actual MLP input
        # -----------------------------------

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
            marker="o"
        )

        plt.axvline(
            center,
            linestyle="--",
            label="True peak"
        )

        plt.axvline(
            predicted_center,
            linestyle=":",
            label="MLP prediction"
        )

        plt.xlabel("Time [sec]")
        plt.ylabel("Block mean")

        plt.title(
            "MLP Input: Block Means"
        )

        plt.legend()
        plt.grid()

        plt.show()

# ============================================================
# Run experiment for multiple SNR values
# ============================================================

def run_snr_experiment(
        snr_values,
        fs,
        duration,
        sigma,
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

    mean_errors_ms = []
    median_errors_ms = []
    max_errors_ms = []

    for i, snr_db in enumerate(snr_values):

        print("\n")
        print("=" * 60)
        print(f"STARTING EXPERIMENT FOR SNR = {snr_db} dB")
        print("=" * 60)

        # ----------------------------------------------------
        # Reproducibility for this experiment
        # ----------------------------------------------------

        np.random.seed(random_seed + i)
        torch.manual_seed(random_seed + i)

        # ----------------------------------------------------
        # Create training data
        # ----------------------------------------------------

        print("Creating training data...")

        X_train, y_train = create_dataset(
            n_samples=n_train,
            fs=fs,
            duration=duration,
            sigma=sigma,
            amplitude=amplitude,
            snr_db=snr_db,
            mean_window_size=mean_window_size,
            seed=1000 + i
        )

        # ----------------------------------------------------
        # Create validation data
        # ----------------------------------------------------

        print("Creating validation data...")

        X_val, y_val = create_dataset(
            n_samples=n_val,
            fs=fs,
            duration=duration,
            sigma=sigma,
            amplitude=amplitude,
            snr_db=snr_db,
            mean_window_size=mean_window_size,
            seed=2000 + i
        )

        # ----------------------------------------------------
        # Create test data
        # ----------------------------------------------------

        print("Creating test data...")

        X_test, y_test = create_dataset(
            n_samples=n_test,
            fs=fs,
            duration=duration,
            sigma=sigma,
            amplitude=amplitude,
            snr_db=snr_db,
            mean_window_size=mean_window_size,
            seed=3000 + i
        )

        print(
            "Dataset shapes:",
            X_train.shape,
            X_val.shape,
            X_test.shape
        )

        # ----------------------------------------------------
        # Convert to PyTorch tensors
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Create datasets
        # ----------------------------------------------------

        train_dataset = TensorDataset(
            X_train_tensor,
            y_train_tensor
        )

        val_dataset = TensorDataset(
            X_val_tensor,
            y_val_tensor
        )

        # ----------------------------------------------------
        # Create DataLoaders
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Create a NEW MLP for this SNR
        # ----------------------------------------------------

        input_size = X_train.shape[1]

        model = GaussianPeakMLP(
            input_size=input_size
        )

        print("\nModel:")
        print(model)

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        print(
            f"\nTraining MLP for SNR = {snr_db} dB...\n"
        )

        train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            learning_rate=learning_rate
        )

        # ----------------------------------------------------
        # Test
        # ----------------------------------------------------

        (
            predicted_centers,
            true_centers,
            errors
        ) = evaluate_model(
            model=model,
            X_test=X_test,
            y_test=y_test,
            duration=duration
        )

        # errors are currently in seconds
        errors_ms = errors * 1000

        mean_error_ms = np.mean(errors_ms)
        median_error_ms = np.median(errors_ms)
        max_error_ms = np.max(errors_ms)

        mean_errors_ms.append(
            mean_error_ms
        )

        median_errors_ms.append(
            median_error_ms
        )

        max_errors_ms.append(
            max_error_ms
        )

        print("\n--------------------------------")
        print(f"SNR = {snr_db} dB")
        print(
            f"Mean error   = {mean_error_ms:.3f} ms"
        )
        print(
            f"Median error = {median_error_ms:.3f} ms"
        )
        print(
            f"Maximum error = {max_error_ms:.3f} ms"
        )
        print("--------------------------------")

    return (
        np.array(mean_errors_ms),
        np.array(median_errors_ms),
        np.array(max_errors_ms)
    )

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # ========================================================
    # PARAMETERS
    # ========================================================

    FS = 1000

    DURATION = 8

    SIGMA = 0.1

    AMPLITUDE = 1.0

    MEAN_WINDOW_SIZE = 100

    N_TRAIN = 10000

    N_VAL = 2000

    N_TEST = 2000

    BATCH_SIZE = 128

    EPOCHS = 100

    LEARNING_RATE = 0.001

    RANDOM_SEED = 42


    # ========================================================
    # SNR values that we want to test
    # ========================================================

    SNR_VALUES = np.array([
        -5,
        -10,
        -15,
        -20,
        -25,
        -30,
        -35,
        -40
    ])


    # ========================================================
    # Run all experiments
    # ========================================================

    (
        mean_errors_ms,
        median_errors_ms,
        max_errors_ms
    ) = run_snr_experiment(

        snr_values=SNR_VALUES,

        fs=FS,

        duration=DURATION,

        sigma=SIGMA,

        amplitude=AMPLITUDE,

        mean_window_size=MEAN_WINDOW_SIZE,

        n_train=N_TRAIN,

        n_val=N_VAL,

        n_test=N_TEST,

        batch_size=BATCH_SIZE,

        epochs=EPOCHS,

        learning_rate=LEARNING_RATE,

        random_seed=RANDOM_SEED
    )


    # ========================================================
    # Print final results
    # ========================================================

    print("\n")
    print("=" * 70)
    print("FINAL SNR RESULTS")
    print("=" * 70)

    for snr, mean_error, median_error, max_error in zip(
            SNR_VALUES,
            mean_errors_ms,
            median_errors_ms,
            max_errors_ms
    ):

        print(
            f"SNR = {snr:5.1f} dB | "
            f"Mean = {mean_error:8.3f} ms | "
            f"Median = {median_error:8.3f} ms | "
            f"Max = {max_error:8.3f} ms"
        )


    # ========================================================
    # Plot Mean Absolute Error vs SNR
    # ========================================================

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        SNR_VALUES,
        mean_errors_ms,
        marker="o",
        linewidth=2,
        markersize=8
    )

    plt.xlabel(
        "SNR [dB]"
    )

    plt.ylabel(
        "Mean Absolute Peak Error [ms]"
    )

    plt.title(
        "MLP Peak Localization Error vs SNR"
    )

    plt.grid(
        True,
        linestyle="--",
        alpha=0.5
    )

    # Write the error above every point
    for snr, error in zip(
            SNR_VALUES,
            mean_errors_ms
    ):

        plt.annotate(
            f"{error:.2f} ms",
            xy=(snr, error),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center"
        )

    plt.tight_layout()

    plt.show()
















    # ========================================================
    # PARAMETERS
    # ========================================================

    FS = 1000

    DURATION = 8

    SIGMA = 0.1

    AMPLITUDE = 1.0

    SNR_DB = -5

    MEAN_WINDOW_SIZE = 100

    N_TRAIN = 10000

    N_VAL = 2000

    N_TEST = 2000

    BATCH_SIZE = 128

    EPOCHS = 100

    LEARNING_RATE = 0.001

    RANDOM_SEED = 42

    # ========================================================
    # Reproducibility
    # ========================================================

    np.random.seed(
        RANDOM_SEED
    )

    torch.manual_seed(
        RANDOM_SEED
    )

    # ========================================================
    # CREATE TRAINING DATA
    # ========================================================

    print(
        "Creating training data..."
    )

    X_train, y_train = create_dataset(
        n_samples=N_TRAIN,
        fs=FS,
        duration=DURATION,
        sigma=SIGMA,
        amplitude=AMPLITUDE,
        snr_db=SNR_DB,
        mean_window_size=MEAN_WINDOW_SIZE,
        seed=1
    )

    # ========================================================
    # CREATE VALIDATION DATA
    # ========================================================

    print(
        "Creating validation data..."
    )

    X_val, y_val = create_dataset(
        n_samples=N_VAL,
        fs=FS,
        duration=DURATION,
        sigma=SIGMA,
        amplitude=AMPLITUDE,
        snr_db=SNR_DB,
        mean_window_size=MEAN_WINDOW_SIZE,
        seed=2
    )

    # ========================================================
    # CREATE TEST DATA
    # ========================================================

    print(
        "Creating test data..."
    )

    X_test, y_test = create_dataset(
        n_samples=N_TEST,
        fs=FS,
        duration=DURATION,
        sigma=SIGMA,
        amplitude=AMPLITUDE,
        snr_db=SNR_DB,
        mean_window_size=MEAN_WINDOW_SIZE,
        seed=3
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
    # Convert to tensors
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
    # CREATE MODEL
    # ========================================================

    input_size = (
        X_train.shape[1]
    )

    print(
        "\nMLP input size =",
        input_size
    )

    model = GaussianPeakMLP(
        input_size=input_size
    )

    print("\nModel:")
    print(model)

    # ========================================================
    # TRAIN
    # ========================================================

    print(
        "\nStarting training...\n"
    )

    train_losses, val_losses = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE
    )

    # ========================================================
    # TEST
    # ========================================================

    (
        predicted_centers,
        true_centers,
        errors
    ) = evaluate_model(
        model=model,
        X_test=X_test,
        y_test=y_test,
        duration=DURATION
    )

    # ========================================================
    # Plot training
    # ========================================================

    plot_losses(
        train_losses,
        val_losses
    )

    # ========================================================
    # Predicted peak vs true peak
    # ========================================================

    plt.figure(
        figsize=(7, 7)
    )

    plt.scatter(
        true_centers,
        predicted_centers,
        alpha=0.4
    )

    plt.plot(
        [0, DURATION],
        [0, DURATION],
        linestyle="--"
    )

    plt.xlabel(
        "True peak [sec]"
    )

    plt.ylabel(
        "Predicted peak [sec]"
    )

    plt.title(
        "MLP: True Peak vs Predicted Peak"
    )

    plt.grid()

    plt.show()

    # ========================================================
    # Error histogram
    # ========================================================

    plt.figure(
        figsize=(9, 5)
    )

    plt.hist(
        errors * 1000,
        bins=50
    )

    plt.xlabel(
        "Absolute peak error [ms]"
    )

    plt.ylabel(
        "Number of samples"
    )

    plt.title(
        "MLP Peak Localization Error"
    )

    plt.grid()

    plt.show()

    # ========================================================
    # Individual examples
    # ========================================================

    plot_examples(
        model=model,
        n_examples=5,
        fs=FS,
        duration=DURATION,
        sigma=SIGMA,
        amplitude=AMPLITUDE,
        snr_db=SNR_DB,
        mean_window_size=MEAN_WINDOW_SIZE
    )


