import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
from scipy import signal
from scipy.signal import butter, sosfilt, iirnotch, lfilter


# --------------------------------------------------
# 1. Read audio from a given path
# --------------------------------------------------
def read_audio(path):
    x, fs = sf.read(path)

    # Convert stereo to mono
    if x.ndim > 1:
        x = np.mean(x, axis=1)

    return x, fs


# --------------------------------------------------
# 2. Save audio to a given path
# --------------------------------------------------
def write_audio(path, x, fs):
    sf.write(path, x, fs)


# --------------------------------------------------
# 3. Analyze an already-loaded audio signal
# --------------------------------------------------
def analyze_audio(x, fs, nperseg=1024, noverlap=512):

    # ---------- Time domain ----------
    t = np.arange(len(x)) / fs

    # ---------- PSD ----------
    f_psd, Pxx = signal.welch(
        x,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap
    )

    # ---------- STFT ----------
    f_stft, t_stft, Zxx = signal.stft(
        x,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap
    )

    magnitude_db = 20 * np.log10(np.abs(Zxx) + 1e-12)

    # ---------- Plot ----------
    plt.figure(figsize=(12, 10))

    # Time-domain signal
    plt.subplot(3, 1, 1)
    plt.plot(t, x)
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")
    plt.title("Signal in Time Domain")
    plt.grid()

    # PSD
    plt.subplot(3, 1, 2)
    plt.semilogy(f_psd, Pxx)
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("PSD [Power/Hz]")
    plt.title("Power Spectral Density")
    plt.grid()

    # STFT
    plt.subplot(3, 1, 3)
    plt.pcolormesh(
        t_stft,
        f_stft,
        magnitude_db,
        shading="gouraud"
    )

    plt.xlabel("Time [s]")
    plt.ylabel("Frequency [Hz]")
    plt.title("STFT Spectrogram")
    plt.colorbar(label="Magnitude [dB]")

    plt.tight_layout()
    plt.show()



# --------------------------------------------------
# 4. zoom in
# --------------------------------------------------


def zoom_analyze_audio(x, fs,duration_to_show,start_time = 0.0 ,nperseg=1024, noverlap=512):

    # ---------- Time domain ----------
    t = np.arange(len(x)) / fs

    # ----------ZOOM in Time domain ----------
    start_idx = int(start_time * fs)
    end_idx = int((start_time + duration_to_show) * fs)


    # ---------- PSD ----------
    f_psd, Pxx = signal.welch(
        x,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap
    )

    # ---------- STFT ----------
    f_stft, t_stft, Zxx = signal.stft(
        x,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap
    )

    magnitude_db = 20 * np.log10(np.abs(Zxx) + 1e-12)

    # ---------- Plot ----------
    plt.figure(figsize=(12, 10))

    # Time-domain signal
    plt.subplot(3, 1, 1)
    plt.plot(t[start_idx:end_idx], x[start_idx:end_idx])
    plt.xlabel("ZOOM in Time [s]")
    plt.ylabel("Amplitude")
    plt.title("Zoom in Signal in Time Domain")
    plt.grid()

    # PSD
    plt.subplot(3, 1, 2)
    plt.semilogy(f_psd, Pxx)
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("PSD [Power/Hz]")
    plt.title("Power Spectral Density")
    plt.grid()

    # STFT
    plt.subplot(3, 1, 3)
    plt.pcolormesh(
        t_stft,
        f_stft,
        magnitude_db,
        shading="gouraud"
    )

    plt.xlabel("Time [s]")
    plt.ylabel("Frequency [Hz]")
    plt.title("STFT Spectrogram")
    plt.colorbar(label="Magnitude [dB]")

    plt.tight_layout()
    plt.show()



# --------------------------------------------------
# 5. Example of changing the audio signal
# --------------------------------------------------
def change_volume(x, gain):
    y = gain * x

    # Prevent clipping
    y = np.clip(y, -1, 1)

    return y

def causal_notch_filter(x, fs, notch_freq=193.36, Q=40):
    """
    Causal notch filter.

    Parameters
    ----------
    x : np.ndarray
        Input signal.
    fs : float
        Sampling frequency [Hz].
    notch_freq : fשloat
        Frequency to suppress [Hz].
    Q : float
        Quality factor.
        Higher Q -> narrower notch.

    Returns
    -------
    y : np.ndarray
        Filtered signal.
    b, a : filter coefficients
    """

    b, a = iirnotch(
        w0=notch_freq,
        Q=Q,
        fs=fs
    )

    y = lfilter(b, a, x)

    return y, b, a

# --------------------------------------------------
#  Apply highpass filter to a signal
# -

def causal_highpass_filter(x, fs, cutoff=100, order=4):
    """
    Causal Butterworth High-Pass Filter.

    Parameters
    ----------
    x : np.ndarray
        Input signal.
    fs : float
        Sampling frequency [Hz].
    cutoff : float
        High-pass cutoff frequency [Hz].
    order : int
        Filter order.

    Returns
    -------
    y : np.ndarray
        Filtered signal.
    sos : np.ndarray
        Filter coefficients in second-order-sections form.
    """

    # Create causal Butterworth HPF
    sos = butter(
        N=order,
        Wn=cutoff,
        btype='highpass',
        fs=fs,
        output='sos'
    )

    # Causal filtering
    y = sosfilt(sos, x)

    return y, sos

