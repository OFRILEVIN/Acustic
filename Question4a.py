
import numpy as np
from scipy import signal
import Question1

import numpy as np


def gaussian_with_white_noise(
    fs,
    duration,
    snr_db=-10,
    amplitude=1.0,
    center=None,
    sigma=0.1,
    seed=None
):
    """
    Generate a Gaussian pulse with additive white Gaussian noise
    according to a desired SNR.

    Parameters
    ----------
    fs : float
        Sampling frequency [Hz].

    duration : float
        Signal duration [seconds].

    snr_db : float
        Desired signal-to-noise ratio in dB.

    amplitude : float
        Peak amplitude of the Gaussian pulse.

    center : float or None
        Center time of the Gaussian pulse [seconds].
        If None, center = duration / 2.

    sigma : float
        Standard deviation of the Gaussian pulse [seconds].

    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    t : ndarray
        Time vector.

    gaussian : ndarray
        Clean Gaussian signal.

    noise : ndarray
        White Gaussian noise.

    noisy_signal : ndarray
        Gaussian signal + noise.
    """

    # Time vector
    t = np.arange(0, duration, 1 / fs)

    # Center Gaussian in the middle by default
    if center is None:
        center = duration / 2

    # Gaussian pulse
    gaussian = amplitude * np.exp(
        -(t - center)**2 / (2 * sigma**2)
    )

    # Average signal power
    signal_power = np.mean(gaussian**2)

    # Convert SNR from dB to linear scale
    snr_linear = 10**(snr_db / 10)

    # Required noise power
    noise_power = signal_power / snr_linear

    # For zero-mean Gaussian white noise:
    # variance = noise power
    noise_std = np.sqrt(noise_power)

    # Generate white Gaussian noise
    rng = np.random.default_rng(seed)
    noise = noise_std * rng.standard_normal(len(t))

    # Add noise to signal
    noisy_signal = gaussian + noise

    return t, gaussian, noise, noisy_signal

import numpy as np


def find_gaussian_peak(
    signal,
    fs,
    avg_window_time,
    diff_window_size,
    decreasing_percentage,
    bool_window_size,
    true_percentage,
    step_size=1
):
    """
    Find the approximate Gaussian peak in a noisy signal.

    The algorithm:
    1. Calculate averages over time windows.
    2. Calculate differences between consecutive averages.
    3. Look at windows of differences.
    4. Mark a window True if enough differences are negative.
    5. Look at windows of these True/False values.
    6. If enough are True, return the corresponding time.

    Parameters
    ----------
    signal : np.ndarray
        Noisy input signal.

    fs : float
        Sampling frequency [Hz].

    avg_window_time : float
        Length of each averaging window [seconds].

    diff_window_size : int
        Number of consecutive differences examined together.

    decreasing_percentage : float
        Required fraction of negative differences.
        Example: 0.7 means at least 70%.

    bool_window_size : int
        Number of consecutive True/False decisions examined together.

    true_percentage : float
        Required fraction of True values in the Boolean window.

    step_size : int
        Step, in difference indices, between consecutive difference windows.

    Returns
    -------
    peak_time : float or None
        Estimated Gaussian peak time.

    means : np.ndarray
        Array of local means.

    differences : np.ndarray
        Differences between consecutive means.

    decreasing_flags : np.ndarray
        True/False result for each difference window.
    """

    # --------------------------------------------------
    # 1. Convert averaging-window time to samples
    # --------------------------------------------------

    avg_window_samples = int(avg_window_time * fs)

    if avg_window_samples <= 0:
        raise ValueError("avg_window_time is too small.")

    # --------------------------------------------------
    # 2. Calculate means
    # --------------------------------------------------

    means = []
    mean_times = []

    for start in range(
        0,
        len(signal) - avg_window_samples + 1,
        avg_window_samples
    ):

        window = signal[start:start + avg_window_samples]

        means.append(np.mean(window))

        # Time associated with the beginning of the mean window
        mean_times.append(start / fs)

    means = np.asarray(means)
    mean_times = np.asarray(mean_times)

    # --------------------------------------------------
    # 3. Differences between consecutive means
    # --------------------------------------------------

    differences = np.diff(means)

    # Time of a difference = start time of its first mean
    difference_times = mean_times[:-1]

    # --------------------------------------------------
    # 4. Windows of differences
    # --------------------------------------------------

    decreasing_flags = []
    flag_times = []

    for start in range(
        0,
        len(differences) - diff_window_size + 1,
        step_size
    ):

        diff_window = differences[
            start:start + diff_window_size
        ]

        # Percentage of decreasing steps
        decreasing_fraction = np.mean(diff_window < 0)

        if decreasing_fraction >= decreasing_percentage:
            decreasing_flags.append(True)
        else:
            decreasing_flags.append(False)

        # Time = beginning of first difference in the window
        flag_times.append(difference_times[start])

    decreasing_flags = np.asarray(decreasing_flags, dtype=bool)
    flag_times = np.asarray(flag_times)

    # --------------------------------------------------
    # 5. Look for a sufficiently long / consistent
    #    sequence of decreasing windows
    # --------------------------------------------------

    for i in range(
        len(decreasing_flags) - bool_window_size + 1
    ):

        bool_window = decreasing_flags[
            i:i + bool_window_size
        ]

        fraction_true = np.mean(bool_window)

        if fraction_true >= true_percentage:

            peak_time = flag_times[i]

            return (
                peak_time,
                means,
                differences,
                decreasing_flags
            )

    # No peak found
    return None, means, differences, decreasing_flags


fs = 90000
windowalen = 500
windowblen =400
percent = 90
t, gausiann,noise, noise_signal = gaussian_with_white_noise(fs, 8)

peak_time, means, differences, flags = find_gaussian_peak(
    signal=noise_signal,
    fs=90000,
    avg_window_time=0.1,
    diff_window_size=5,
    decreasing_percentage=0.8,
    bool_window_size=5,
    true_percentage=0.8,
    step_size=1
)

print("Estimated peak time:", peak_time)


f_stft, t_stft, Zxx = signal.stft(
        noise_signal,
        fs=fs,
        nperseg=100,
        noverlap=50
    )
Z_real = np.real(Zxx)
idx0 = np.argmin(np.abs(f_stft))
Z_dc = Z_real[idx0, :]

fs = 16000          # Sampling frequency [Hz]
duration = 5       # Signal duration [sec]

t = np.arange(0, duration, 1/fs)

A = 2.0            # Amplitude
t0 = 2.5           # Center of Gaussian [sec]
sigma = 0.7       # Width of Gaussian [sec]

x = A * np.exp(-(t - t0)**2 / (2 * sigma**2))
#uestion1.analyze_audio(x, fs)