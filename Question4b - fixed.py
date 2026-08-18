import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. Create sine signal
# ============================================================

def create_sine(
        frequency,
        phase,
        fs,
        duration,
        amplitude=1.0
):
    t = np.arange(0, duration, 1 / fs)

    x = amplitude * np.sin(
        2 * np.pi * frequency * t + phase
    )

    return t, x


# ============================================================
# 2. Add white Gaussian noise according to desired SNR
# ============================================================

def add_white_noise_snr(
        signal,
        snr_db,
        seed=None
):
    rng = np.random.default_rng(seed)

    # Signal power
    signal_power = np.mean(signal ** 2)

    # Convert SNR from dB to linear scale
    snr_linear = 10 ** (snr_db / 10)

    # SNR = signal_power / noise_power
    noise_power = signal_power / snr_linear

    noise_std = np.sqrt(noise_power)

    noise = rng.normal(
        loc=0,
        scale=noise_std,
        size=len(signal)
    )

    noisy_signal = signal + noise

    return noisy_signal


# ============================================================
# 3. Verify whether candidate extremum is real
# ============================================================

def verify_extreme(
        x,
        index,
        neighborhood_size,
        required_percent,
        tolerance_percent=1.0
):

    extreme_value = x[index]

    start = max(
        0,
        index - neighborhood_size
    )

    end = min(
        len(x),
        index + neighborhood_size + 1
    )

    neighborhood = x[start:end]

    # allowed deviation from extremum
    tolerance = (
        abs(extreme_value)
        * tolerance_percent
        / 100
    )

    lower_bound = extreme_value - tolerance
    upper_bound = extreme_value + tolerance

    close_points = (
        (neighborhood >= lower_bound)
        &
        (neighborhood <= upper_bound)
    )

    percent_close = (
        100 * np.mean(close_points)
    )

    is_valid = (
        percent_close >= required_percent
    )

    return is_valid, percent_close


# ============================================================
# 4. Find valid maximum/minimum
# ============================================================

def find_valid_extreme(
        x,
        neighborhood_size,
        required_percent,
        tolerance_percent=1.0,
        extreme_type="max"
):

    valid_mask = np.ones(
        len(x),
        dtype=bool
    )

    while np.any(valid_mask):

        available_indices = np.where(
            valid_mask
        )[0]

        available_values = x[
            available_indices
        ]

        if extreme_type == "max":

            local_index = np.argmax(
                available_values
            )

        elif extreme_type == "min":

            local_index = np.argmin(
                available_values
            )

        else:

            raise ValueError(
                "extreme_type must be 'max' or 'min'"
            )

        original_index = (
            available_indices[local_index]
        )

        is_valid, percent = verify_extreme(
            x=x,
            index=original_index,
            neighborhood_size=neighborhood_size,
            required_percent=required_percent,
            tolerance_percent=tolerance_percent
        )

        if is_valid:

            return (
                original_index,
                x[original_index]
            )

        # candidate considered noise
        valid_mask[original_index] = False

    raise ValueError(
        "No valid extremum found"
    )


# ============================================================
# 5. Find all times close to the detected extremum
# ============================================================

def find_all_extreme_times(
        t,
        x,
        extreme_value,
        tolerance_percent=1.0
):

    tolerance = (
        abs(extreme_value)
        * tolerance_percent
        / 100
    )

    lower_bound = (
        extreme_value - tolerance
    )

    upper_bound = (
        extreme_value + tolerance
    )

    close_indices = np.where(
        (x >= lower_bound)
        &
        (x <= upper_bound)
    )[0]

    if len(close_indices) == 0:

        raise ValueError(
            "No samples close to extremum"
        )

    # ========================================================
    # Group consecutive samples
    # ========================================================

    groups = []

    current_group = [
        close_indices[0]
    ]

    for i in range(
            1,
            len(close_indices)
    ):

        if (
            close_indices[i]
            ==
            close_indices[i - 1] + 1
        ):

            current_group.append(
                close_indices[i]
            )

        else:

            groups.append(
                current_group
            )

            current_group = [
                close_indices[i]
            ]

    groups.append(
        current_group
    )

    # ========================================================
    # One representative time for each maximum/minimum
    # ========================================================

    extreme_times = []

    for group in groups:

        middle_index = (
            group[len(group) // 2]
        )

        extreme_times.append(
            t[middle_index]
        )

    return np.array(
        extreme_times
    )


# ============================================================
# 6. Estimate frequency
# ============================================================

def estimate_sine_frequency(
        t,
        x,
        neighborhood_size=10,
        required_percent=40,
        tolerance_percent=20,
        extreme_type="max"
):

    index, extreme_value = (
        find_valid_extreme(
            x=x,
            neighborhood_size=neighborhood_size,
            required_percent=required_percent,
            tolerance_percent=tolerance_percent,
            extreme_type=extreme_type
        )
    )

    extreme_times = (
        find_all_extreme_times(
            t=t,
            x=x,
            extreme_value=extreme_value,
            tolerance_percent=tolerance_percent
        )
    )

    if len(extreme_times) < 2:

        raise ValueError(
            "Not enough extrema"
        )

    # Difference between consecutive extrema
    periods = np.diff(
        extreme_times
    )

    # Estimated period
    estimated_period = np.mean(
        periods
    )

    # Estimated frequency
    estimated_frequency = (
        1 / estimated_period
    )

    return (
        estimated_frequency,
        extreme_times
    )


# ============================================================
# 7. Single experiment
# ============================================================

def run_single_experiment(
        true_frequency,
        fs,
        duration,
        snr_db,
        phase=None,
        amplitude=1.0,
        neighborhood_size=10,
        required_percent=50,
        tolerance_percent=1.0,
        extreme_type="max",
        seed=None
):

    rng = np.random.default_rng(seed)

    if phase is None:

        phase = rng.uniform(
            0,
            2 * np.pi
        )

    t, clean_signal = create_sine(
        frequency=true_frequency,
        phase=phase,
        fs=fs,
        duration=duration,
        amplitude=amplitude
    )

    noisy_signal = add_white_noise_snr(
        signal=clean_signal,
        snr_db=snr_db,
        seed=seed
    )

    estimated_frequency, extreme_times = (
        estimate_sine_frequency(
            t=t,
            x=noisy_signal,
            neighborhood_size=neighborhood_size,
            required_percent=required_percent,
            tolerance_percent=tolerance_percent,
            extreme_type=extreme_type
        )
    )

    error = abs(
        estimated_frequency
        -
        true_frequency
    )

    return (
        estimated_frequency,
        error,
        t,
        clean_signal,
        noisy_signal,
        extreme_times
    )


# ============================================================
# 8. Run experiments over different SNR values
# ============================================================

def test_over_snr(
        true_frequency,
        fs,
        duration,
        snr_values,
        num_trials=100,
        amplitude=1.0,
        neighborhood_size=10,
        required_percent=50,
        tolerance_percent=1.0,
        extreme_type="max"
):

    mean_errors = []
    std_errors = []

    success_rates = []

    for snr_db in snr_values:

        errors = []

        successes = 0

        for trial in range(num_trials):

            try:

                (
                    estimated_frequency,
                    error,
                    t,
                    clean_signal,
                    noisy_signal,
                    extreme_times
                ) = run_single_experiment(

                    true_frequency=true_frequency,
                    fs=fs,
                    duration=duration,
                    snr_db=snr_db,

                    phase=None,

                    amplitude=amplitude,

                    neighborhood_size=neighborhood_size,

                    required_percent=required_percent,

                    tolerance_percent=tolerance_percent,

                    extreme_type=extreme_type,

                    seed=trial
                )

                errors.append(
                    error
                )

                successes += 1

            except ValueError:

                # Algorithm failed
                pass

        if len(errors) > 0:

            mean_error = np.mean(
                errors
            )

            std_error = np.std(
                errors
            )

        else:

            mean_error = np.nan
            std_error = np.nan

        success_rate = (
            100
            *
            successes
            /
            num_trials
        )

        mean_errors.append(
            mean_error
        )

        std_errors.append(
            std_error
        )

        success_rates.append(
            success_rate
        )

        print(
            f"SNR = {snr_db:5.1f} dB | "
            f"Mean error = {mean_error:.4f} Hz | "
            f"Success = {success_rate:.1f}%"
        )

    return (
        np.array(mean_errors),
        np.array(std_errors),
        np.array(success_rates)
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Signal parameters
    # --------------------------------------------------------

    true_frequency = 10       # Hz

    fs = 1000                # Hz

    duration = 5              # seconds

    amplitude = 1.0

    # --------------------------------------------------------
    # Algorithm parameters
    # --------------------------------------------------------

    neighborhood_size = 10

    required_percent = 50

    tolerance_percent = 20

    extreme_type = "max"

    # --------------------------------------------------------
    # SNR values
    # --------------------------------------------------------

    snr_values = np.arange(
        100,
        40,
        30

    )

    num_trials = 10

    # --------------------------------------------------------
    # Run experiments
    # --------------------------------------------------------

    (
        mean_errors,
        std_errors,
        success_rates
    ) = test_over_snr(

        true_frequency=true_frequency,

        fs=fs,

        duration=duration,

        snr_values=snr_values,

        num_trials=num_trials,

        amplitude=amplitude,

        neighborhood_size=neighborhood_size,

        required_percent=required_percent,

        tolerance_percent=tolerance_percent,

        extreme_type=extreme_type
    )

    # ========================================================
    # Graph 1: Mean frequency error vs SNR
    # ========================================================

    plt.figure(figsize=(9, 5))

    plt.plot(
        snr_values,
        mean_errors,
        marker="o"
    )

    plt.xlabel(
        "SNR [dB]"
    )

    plt.ylabel(
        "Mean Absolute Frequency Error [Hz]"
    )

    plt.title(
        "Frequency Estimation Error vs SNR"
    )

    plt.grid(True)

    plt.show()

    # ========================================================
    # Graph 2: Error with standard deviation
    # ========================================================

    plt.figure(figsize=(9, 5))

    plt.errorbar(
        snr_values,
        mean_errors,
        yerr=std_errors,
        marker="o",
        capsize=4
    )

    plt.xlabel(
        "SNR [dB]"
    )

    plt.ylabel(
        "Absolute Frequency Error [Hz]"
    )

    plt.title(
        "Mean Frequency Error ± Standard Deviation"
    )

    plt.grid(True)

    plt.show()

    # ========================================================
    # Graph 3: Algorithm success rate
    # ========================================================

    plt.figure(figsize=(9, 5))

    plt.plot(
        snr_values,
        success_rates,
        marker="o"
    )

    plt.xlabel(
        "SNR [dB]"
    )

    plt.ylabel(
        "Successful Estimation [%]"
    )

    plt.title(
        "Algorithm Success Rate vs SNR"
    )

    plt.ylim(
        0,
        105
    )

    plt.grid(True)

    plt.show()
