import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
from scipy import signal
import Question1

#reading sine_1
filename_sine_3 = "sine_4.wav"
sine_3, fs_sine_3 = Question1.read_audio(filename_sine_3)


#Sampling frequencys
print(f"Sampling frequency: {fs_sine_3} Hz")
#Question1.zoom_analyze_audio(sine_3,fs_sine_3,0.01)
#Question1.zoom_analyze_audio(sine_3,fs_sine_3,0.4,0.0001)


#Question1.analyze_audio(sine_3,fs_sine_3)
#Question1.zoom_analyze_audio(sine_2,fs_sine_2,0.4,0.66)
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Parameters
# -----------------------------
x = np.linspace(-4 * np.pi, 4 * np.pi, 4000)
N = 20  # number of Fourier harmonics

# -----------------------------
# Periodic extension of f(x)=x/pi
# Period = 2*pi
# -----------------------------
f_periodic = ((x + np.pi) % (2 * np.pi) - np.pi) / np.pi

# -----------------------------
# Fourier series
#
# f(x) = 2/pi * sum_{n=1}^\infty (-1)^(n+1) sin(nx)/n
# -----------------------------
f_fourier = np.zeros_like(x)

for n in range(1, N + 1):
    f_fourier += (2 / np.pi) * ((-1) ** (n + 1)) * np.sin(n * x) / n

# -----------------------------
# Plot
# -----------------------------
plt.figure(figsize=(12, 5))

plt.plot(
    x,
    f_periodic,
    label="Periodic extension",
    linewidth=2
)

plt.plot(
    x,
    f_fourier,
    "--",
    label=f"Fourier series, N={N}",
    linewidth=1.5
)

plt.xlabel("x")
plt.ylabel("f(x)")

plt.title(
    r"Periodic extension of $f(x)=x/\pi$ and its Fourier series"
)

plt.grid(True)
plt.legend()

plt.show()



import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# ============================================================
# Parameters
# ============================================================
fs = 1000          # sampling frequency [Hz]
duration = 10      # seconds
f0 = 5             # fundamental frequency [Hz]

t = np.arange(0, duration, 1 / fs)

# ============================================================
# Periodic sawtooth signal
#
# Equivalent to f(x)=x/pi on [-pi,pi],
# repeated periodically.
#
# Here x = 2*pi*f0*t
# ============================================================
x_phase = 2 * np.pi * f0 * t

sawtooth_signal = (
    (x_phase + np.pi) % (2 * np.pi) - np.pi
) / np.pi


# ============================================================
# Plot the signal
# ============================================================
plt.figure(figsize=(12, 4))

plt.plot(t, sawtooth_signal)

plt.xlim(0, 1)
plt.xlabel("Time [s]")
plt.ylabel("Amplitude")
plt.title("Periodic sawtooth signal")

plt.grid(True)
plt.show()


# ============================================================
# PSD using Welch
# ============================================================
frequencies, psd = signal.welch(
    sawtooth_signal,
    fs=fs,
    nperseg=2048
)

plt.figure(figsize=(12, 4))

plt.semilogy(frequencies, psd)

plt.xlim(0, 100)
plt.xlabel("Frequency [Hz]")
plt.ylabel("PSD [Power/Hz]")
plt.title("PSD of the sawtooth signal")

plt.grid(True)
plt.show()


# ============================================================
# STFT
# ============================================================
f_stft, t_stft, Zxx = signal.stft(
    sawtooth_signal,
    fs=fs,
    window="hann",
    nperseg=512,
    noverlap=256
)

# Convert magnitude to dB
magnitude_db = 20 * np.log10(
    np.abs(Zxx) + 1e-12
)

plt.figure(figsize=(12, 5))

plt.pcolormesh(
    t_stft,
    f_stft,
    magnitude_db,
    shading="gouraud"
)

plt.ylim(0, 100)

plt.xlabel("Time [s]")
plt.ylabel("Frequency [Hz]")
plt.title("STFT of the sawtooth signal")

plt.colorbar(label="Magnitude [dB]")

plt.show()