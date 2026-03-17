import mne
import numpy as np
import matplotlib.pyplot as plt
import re

fname = ('dataverse_files/h10.edf')
raw = mne.io.read_raw_edf(fname, preload=True)

raw.set_montage('standard_1020')
raw_cp = raw.copy()

notch = raw_cp.notch_filter(freqs=[50])
notch_cp = notch.copy()

filt = notch_cp.filter(h_freq=50, l_freq=1)

epochs = mne.make_fixed_length_epochs(raw, duration=10.0, overlap=1.0)

# Compute time-frequency representation using Morlet wavelets
frequencies = np.arange(1, 50, 2)  # 1-50 Hz
power = mne.time_frequency.tfr_morlet(epochs, freqs=frequencies, n_cycles=2, return_itc=False)

# Plot the time-frequency representation (spectrogram-like)
power.plot(picks='eeg', baseline=(None, 0), mode='logratio', title='Spectrogram')
