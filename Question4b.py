import numpy as np
from collections import Counter


def estimate_sine_period_by_your_algorithm(
        signal,
        fs,
        mode="max",
        neighborhood_size=20,
        divisor=100,
        required_percent=0.9,
        time_tolerance_samples=2
):
    """
    Implements the algorithm exactly as described:

    1. Find global minimum / maximum.
    2. Check whether it is a real extremum:
       - Look at a neighborhood around it.
       - Define tolerance = |extremum_value| / divisor.
       - Check what percentage of points in the neighborhood
         are inside:
             [extremum_value - tolerance,
              extremum_value + tolerance]
       - If the percentage is high enough -> accept.
       - Otherwise remove that point and repeat.

    3. After finding a valid extremum value:
       - Find all samples whose values are close to that extremum value.
       - Group nearby samples that correspond to the same occurrence.
       - Create an array of the times of these occurrences.

    4. Calculate all time differences between consecutive occurrences.

    5. Return the most common time difference as the estimated period.
    """

    signal = np.asarray(signal, dtype=float)

    # ---------------------------------------------------------
    # STEP 1:
    # Work on a copy because suspicious extrema will be removed
    # ---------------------------------------------------------

    working_signal = signal.copy()
    working_indices = np.arange(len(signal))

    while len(working_signal) > 0:

        # Find current global maximum / minimum
        if mode == "max":
            local_idx = np.argmax(working_signal)

        elif mode == "min":
            local_idx = np.argmin(working_signal)

        else:
            raise ValueError("mode must be 'max' or 'min'")

        extremum_value = working_signal[local_idx]

        # -----------------------------------------------------
        # Look at the neighborhood of this point
        # -----------------------------------------------------

        start = max(0, local_idx - neighborhood_size)
        end = min(
            len(working_signal),
            local_idx + neighborhood_size + 1
        )

        neighborhood = working_signal[start:end]

        # value / 100, or generally value / divisor
        tolerance = abs(extremum_value) / divisor

        lower_bound = extremum_value - tolerance
        upper_bound = extremum_value + tolerance

        # Check how many points in the neighborhood
        # are in the required amplitude range
        points_in_range = (
            (neighborhood >= lower_bound) &
            (neighborhood <= upper_bound)
        )

        percent_in_range = np.mean(points_in_range)

        # -----------------------------------------------------
        # If enough nearby points exist -> real extremum
        # -----------------------------------------------------

        if percent_in_range >= required_percent:

            original_extremum_idx = working_indices[local_idx]
            break

        # -----------------------------------------------------
        # Otherwise this extremum is considered noise.
        # Remove it and repeat the algorithm.
        # -----------------------------------------------------

        working_signal = np.delete(
            working_signal,
            local_idx
        )

        working_indices = np.delete(
            working_indices,
            local_idx
        )

    else:
        return None

    # =========================================================
    # STEP 2:
    # Find all times at which approximately the same
    # minimum / maximum value occurs
    # =========================================================

    tolerance = abs(extremum_value) / divisor

    lower_bound = extremum_value - tolerance
    upper_bound = extremum_value + tolerance

    matching_indices = np.where(
        (signal >= lower_bound) &
        (signal <= upper_bound)
    )[0]

    if len(matching_indices) == 0:
        return None

    # ---------------------------------------------------------
    # Nearby indices belong to the same minimum / maximum.
    #
    # Example:
    # [100,101,102, 243,244,245]
    #
    # corresponds to two extrema.
    # ---------------------------------------------------------

    groups = []

    current_group = [matching_indices[0]]

    for idx in matching_indices[1:]:

        if idx - current_group[-1] <= time_tolerance_samples:
            current_group.append(idx)

        else:
            groups.append(current_group)
            current_group = [idx]

    groups.append(current_group)

    # ---------------------------------------------------------
    # One time value for each minimum / maximum occurrence
    # ---------------------------------------------------------

    extremum_indices = []

    for group in groups:

        # Take the middle index of the range
        representative_idx = group[len(group) // 2]

        extremum_indices.append(representative_idx)

    extremum_indices = np.array(extremum_indices)

    extremum_times = extremum_indices / fs

    # =========================================================
    # STEP 3:
    # Calculate time differences between consecutive extrema
    # =========================================================

    if len(extremum_times) < 2:
        return None

    time_differences = np.diff(extremum_times)

    # =========================================================
    # STEP 4:
    # Most common time difference
    # =========================================================

    # Since times are based on samples, it is convenient
    # to calculate the differences in number of samples
    difference_in_samples = np.diff(extremum_indices)

    counter = Counter(difference_in_samples)

    most_common_difference_samples = counter.most_common(1)[0][0]

    estimated_period = most_common_difference_samples / fs

    return {
        "extremum_value": extremum_value,
        "extremum_index": original_extremum_idx,
        "extremum_time": original_extremum_idx / fs,
        "extremum_indices": extremum_indices,
        "extremum_times": extremum_times,
        "time_differences": time_differences,
        "estimated_period": estimated_period,
        "estimated_frequency": 1 / estimated_period
    }
fs = 9600
duration = 5

t = np.arange(0, duration, 1 / fs)

frequency = 5
amplitude = 2

signal = amplitude * np.sin(
    2 * np.pi * frequency * t
)

result = estimate_sine_period_by_your_algorithm(
    signal=signal,
    fs=fs,
    mode="max",
    neighborhood_size=1000,
    divisor=100,
    required_percent=0.9,
    time_tolerance_samples=2
)

print(result)

if result is not None:
    print("Estimated period:", result["estimated_period"])
    print("Estimated frequency:", result["estimated_frequency"])

