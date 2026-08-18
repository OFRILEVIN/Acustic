import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# ============================================================
# Parameters
# ============================================================

fs = 20000                  # Sampling frequency [Hz]
N_fourier = 20             # Number of Fourier harmonics

# Time interval
t = np.arange(
    -4 * np.pi,
    4 * np.pi,
    1 / fs
)

# Period of the periodic extension
T = 2 * np.pi

# Fundamental frequency
f0 = 1 / T

print("Period =", T, "seconds")
print("Fundamental frequency =", f0, "Hz")


# ============================================================
# 1. Periodic extension of f(t) = t/pi
# ============================================================

f_periodic = (
    (t + np.pi) % (2 * np.pi) - np.pi
) / np.pi


# ============================================================
# 2. Fourier series approximation
#
# f(t) =
# (2/pi) * sum_{n=1}^N [(-1)^(n+1) sin(nt)/n]
# ============================================================

f_fourier = np.zeros_like(t)

for n in range(1, N_fourier + 1):

    f_fourier += (
        (2 / np.pi)
        * ((-1) ** (n + 1))
        * np.sin(n * t)
        / n
    )


# ============================================================
# 3. PSD using periodogram
# ============================================================

frequencies, psd = signal.periodogram(
    f_periodic,
    fs=fs,
    window="boxcar",
    nfft=len(f_periodic),
    scaling="density"
)

# Convert PSD to dB
psd_db = 10 * np.log10(
    psd + 1e-20
)


# ============================================================
# 4. STFT
# ============================================================

f_stft, t_stft, Zxx = signal.stft(
    f_periodic,
    fs=fs,
    window="hann",
    nperseg=16384,
    noverlap=15000,
    boundary=None
)

# Shift STFT time so the first sample corresponds to -4*pi
t_stft = t_stft + t[0]

# STFT magnitude in dB
magnitude_db = 20 * np.log10(
    np.abs(Zxx) + 1e-12
)


# ============================================================
# Plot everything in one figure
# ============================================================

fig, ax = plt.subplots(
    4,
    1,
    figsize=(13, 14)
)


# ============================================================
# Plot 1: Periodic extension
# ============================================================

ax[0].plot(
    t,
    f_periodic
)

ax[0].set_xlim(
    -4 * np.pi,
    4 * np.pi
)

ax[0].set_ylim(-1.2, 1.2)

ax[0].set_xlabel("Time [s]")
ax[0].set_ylabel("Amplitude")

ax[0].set_title(
    r"Periodic extension of $f(t)=t/\pi$"
)

ax[0].grid(True)


# ============================================================
# Plot 2: Fourier series approximation
# ============================================================

ax[1].plot(
    t,
    f_periodic,
    label="Periodic signal",
    linewidth=2
)

ax[1].plot(
    t,
    f_fourier,
    "--",
    label=f"Fourier approximation, N={N_fourier}"
)

ax[1].set_xlim(
    -4 * np.pi,
    4 * np.pi
)

ax[1].set_ylim(-1.3, 1.3)

ax[1].set_xlabel("Time [s]")
ax[1].set_ylabel("Amplitude")

ax[1].set_title(
    "Fourier Series Approximation"
)

ax[1].legend()
ax[1].grid(True)


# ============================================================
# Plot 3: PSD in dB
# ============================================================

ax[2].plot(
    frequencies,
    psd_db
)

# Zoom on the first harmonics
ax[2].set_xlim(0, 2)

ax[2].set_ylim(-100, 10)

ax[2].set_xlabel("Frequency [Hz]")
ax[2].set_ylabel("PSD [dB/Hz]")

ax[2].set_title(
    "Power Spectral Density"
)

ax[2].grid(True)


# Mark expected harmonics
for n in range(1, 13):

    harmonic_frequency = n * f0

    ax[2].axvline(
        harmonic_frequency,
        linestyle="--",
        alpha=0.3
    )


# ============================================================
# Plot 4: STFT
# ============================================================

im = ax[3].pcolormesh(
    t_stft,
    f_stft,
    magnitude_db,
    shading="auto"
)

ax[3].set_xlim(
    -4 * np.pi,
    4 * np.pi
)

ax[3].set_ylim(0, 2)

ax[3].set_xlabel("Time [s]")
ax[3].set_ylabel("Frequency [Hz]")

ax[3].set_title(
    "STFT"
)

fig.colorbar(
    im,
    ax=ax[3],
    label="Magnitude [dB]"
)


# ============================================================
# Final layout
# ============================================================

plt.tight_layout()
plt.show()