import h5py
import os
import mne
import matplotlib.pyplot as plt

os.chdir('/Users/scoot/eeg_processing')


mat = h5py.File('4SALVADOR/DATA/S120_virtchandata_clean.mat', 'r')


epochs = mne.read_epochs_fieldtrip(fname = '4SALVADOR/DATA/S120_virtchandata_clean.mat', info = None, data_name = 'AAL10')

# Assume 'epochs' is your MNE Epochs object
channel_types = {ch: 'grad' for ch in epochs.ch_names}
epochs.set_channel_types(channel_types)

import numpy as np
import mne

# Assume 'epochs' is your MNE Epochs object
data = epochs.get_data()  # shape: (n_epochs, n_channels, n_times)

# Min-max scale each channel in each epoch to [-1, 1]
data_norm = np.empty_like(data)
for i in range(data.shape[0]):  # epochs
    for j in range(data.shape[1]):  # channels
        x = data[i, j, :]
        min_val = np.nanmin(x)
        max_val = np.nanmax(x)
        if max_val != min_val:
            data_norm[i, j, :] = -1 + 2 * (x - min_val) / (max_val - min_val)
        else:
            data_norm[i, j, :] = 0  # or np.nan

# Create a new EpochsArray with the normalized data
epochs_norm = mne.EpochsArray(data_norm, epochs.info, events=epochs.events, tmin=epochs.tmin)


epochs_norm.plot_image(picks='grad')

evoked = epochs_norm.average()
evoked.plot()
