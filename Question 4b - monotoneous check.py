import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. Create sine with white Gaussian noise
# ============================================================

def create_noisy_sine(
        frequency,
        fs,
        duration,
        snr_db,
        amplitude=1.0,
        seed=None
):
    """
    Create sine with phase = 0 and add white Gaussian noise
    according to a desired SNR.

    Returns
    -------
    t : ndarray
        Time vector.

    clean_signal : ndarray
        Clean sine.

    noisy_signal : ndarray
        Sine + white Gaussian noise.
    """

    t = np.arange(
        0,
        duration,
        1 / fs
    )

    # Phase = 0
    clean_signal = amplitude * np.sin(
        2 * np.pi * frequency * t
    )

    # Signal power
    signal_power = np.mean(
        clean_signal ** 2
    )

    # Convert SNR from dB to linear
    snr_linear = 10 ** (
        snr_db / 10
    )

    # Noise power
    noise_power = (
        signal_power / snr_linear
    )

    noise_std = np.sqrt(
        noise_power
    )

    rng = np.random.default_rng(
        seed
    )

    noise = rng.normal(
        loc=0,
        scale=noise_std,
        size=len(clean_signal)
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
# 2. Estimate frequency from first peak
# ============================================================

def estimate_frequency_first_peak(
        signal,
        fs,
        avg_window_time,
        diff_window_size=5,
        decreasing_percentage=0.8
):
    """
    Estimate sine frequency assuming phase = 0.

    The algorithm:
    1. Divide signal into averaging windows.
    2. Calculate mean of every window.
    3. Calculate differences between consecutive means.
    4. Look for the first region where enough differences
       are negative.
    5. That region indicates that the sine passed its
       first maximum.

    Since phase = 0:

        first maximum = T / 4

    Therefore:

        f = 1 / (4 * t_peak)
    """

    # --------------------------------------------------------
    # Convert averaging-window time to samples
    # --------------------------------------------------------

    avg_window_samples = int(
        avg_window_time * fs
    )

    if avg_window_samples <= 0:
        raise ValueError(
            "avg_window_time is too small."
        )

    # --------------------------------------------------------
    # Calculate means
    # --------------------------------------------------------

    means = []
    mean_times = []

    for start in range(
            0,
            len(signal) - avg_window_samples + 1,
            avg_window_samples
    ):

        window = signal[
            start:
            start + avg_window_samples
        ]

        means.append(
            np.mean(window)
        )

        # Time associated with center of window
        center_sample = (
            start
            + avg_window_samples / 2
        )

        mean_times.append(
            center_sample / fs
        )

    means = np.asarray(
        means
    )

    mean_times = np.asarray(
        mean_times
    )

    # --------------------------------------------------------
    # Differences between consecutive means
    # --------------------------------------------------------

    differences = np.diff(
        means
    )

    # --------------------------------------------------------
    # Search for first reliable decreasing region
    # --------------------------------------------------------

    for start in range(
            0,
            len(differences)
            - diff_window_size
            + 1
    ):

        diff_window = differences[
            start:
            start + diff_window_size
        ]

        decreasing_fraction = np.mean(
            diff_window < 0
        )

        if (
            decreasing_fraction
            >= decreasing_percentage
        ):

            # Approximate location of the peak
            peak_time = mean_times[
                start
            ]

            if peak_time <= 0:
                continue

            # Because:
            #
            # t_peak = T / 4
            #
            estimated_period = (
                4 * peak_time
            )

            estimated_frequency = (
                1 / estimated_period
            )

            return (
                estimated_frequency,
                peak_time,
                means,
                differences
            )

    raise ValueError(
        "First peak was not detected."
    )


# ============================================================
# 3. Run one noisy experiment
# ============================================================

def run_single_experiment(
        true_frequency,
        fs,
        duration,
        snr_db,
        avg_window_time,
        diff_window_size=5,
        decreasing_percentage=0.8,
        amplitude=1.0,
        seed=None
):
    """
    Generate noisy sine and estimate its frequency.
    """

    (
        t,
        clean_signal,
        noisy_signal
    ) = create_noisy_sine(

        frequency=true_frequency,
        fs=fs,
        duration=duration,
        snr_db=snr_db,
        amplitude=amplitude,
        seed=seed
    )

    (
        estimated_frequency,
        peak_time,
        means,
        differences
    ) = estimate_frequency_first_peak(

        signal=noisy_signal,
        fs=fs,
        avg_window_time=avg_window_time,
        diff_window_size=diff_window_size,
        decreasing_percentage=decreasing_percentage
    )

    frequency_error = abs(
        estimated_frequency
        - true_frequency
    )

    return (
        estimated_frequency,
        frequency_error,
        peak_time,
        t,
        clean_signal,
        noisy_signal
    )


# ============================================================
# 4. Test algorithm over different SNR values
# ============================================================

def test_over_snr(
        true_frequency,
        fs,
        duration,
        snr_values,
        num_trials,
        avg_window_time,
        diff_window_size=5,
        decreasing_percentage=0.8,
        amplitude=1.0
):
    """
    Run many experiments for every SNR value.

    Returns:
        mean_errors
        std_errors
        success_rates
    """

    mean_errors = []
    std_errors = []
    success_rates = []

    for snr_db in snr_values:

        errors = []

        success_count = 0

        for trial in range(
                num_trials
        ):

            try:

                (
                    estimated_frequency,
                    frequency_error,
                    peak_time,
                    t,
                    clean_signal,
                    noisy_signal
                ) = run_single_experiment(

                    true_frequency=true_frequency,
                    fs=fs,
                    duration=duration,
                    snr_db=snr_db,

                    avg_window_time=
                    avg_window_time,

                    diff_window_size=
                    diff_window_size,

                    decreasing_percentage=
                    decreasing_percentage,

                    amplitude=amplitude,

                    seed=trial
                )

                errors.append(
                    frequency_error
                )

                success_count += 1

            except ValueError:
                pass

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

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
            * success_count
            / num_trials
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
            f"SNR = {snr_db:6.1f} dB | "
            f"Mean error = {mean_error:8.4f} Hz | "
            f"Success = {success_rate:6.1f}%"
        )

    return (
        np.asarray(mean_errors),
        np.asarray(std_errors),
        np.asarray(success_rates)
    )


# ============================================================
# 5. MAIN
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Signal parameters
    # --------------------------------------------------------

    true_frequency = 10       # Hz

    fs = 10000                # Hz

    duration = 2              # seconds

    amplitude = 1.0

    # --------------------------------------------------------
    # Algorithm parameters
    # --------------------------------------------------------

    avg_window_time = 0.002

    diff_window_size = 5

    decreasing_percentage = 0.8

    # --------------------------------------------------------
    # Experiment parameters
    # --------------------------------------------------------

    snr_values = np.arange(
        -20,
        21,
        2
    )

    num_trials = 100

    # --------------------------------------------------------
    # Run experiment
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

        avg_window_time=
        avg_window_time,

        diff_window_size=
        diff_window_size,

        decreasing_percentage=
        decreasing_percentage,

        amplitude=amplitude
    )

    # ========================================================
    # Graph 1:
    # Mean absolute frequency error vs SNR
    # ========================================================

    plt.figure(
        figsize=(9, 5)
    )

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
    # Graph 2:
    # Mean error + standard deviation
    # ========================================================

    plt.figure(
        figsize=(9, 5)
    )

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
        "Frequency Error Mean ± Standard Deviation"
    )

    plt.grid(True)

    plt.show()

    # ========================================================
    # Graph 3:
    # Success rate
    # ========================================================

    plt.figure(
        figsize=(9, 5)
    )

    plt.plot(
        snr_values,
        success_rates,
        marker="o"
    )

    plt.xlabel(
        "SNR [dB]"
    )

    plt.ylabel(
        "Successful Detection [%]"
    )

    plt.title(
        "First Peak Detection Success Rate vs SNR"
    )

    plt.ylim(
        0,
        105
    )

    plt.grid(True)

    plt.show()