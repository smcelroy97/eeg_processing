import mne
import numpy as np
import matplotlib.pyplot as plt

fname = ('ASZED-153/ASZED/version_1.1/node_1/subset_1/subject_10/1/Phase 4.edf')
raw = mne.io.read_raw_edf(fname, preload=True)
epochs = mne.Epochs(raw)

plt.figure()
sampling_freq = raw.info["sfreq"]
start_stop_seconds = np.array([5, 40])
start_sample, stop_sample = (start_stop_seconds * sampling_freq).astype(int)
channel_index = 18
raw_selection = raw[channel_index, start_sample:stop_sample]
x = raw_selection[1]
y = raw_selection[0].T
plt.plot(x, y)
plt.show()

plt.figure()
channel_names = ['Cz[19]', 'Pz[18]']
two_meg_chans = raw[channel_names, start_sample:stop_sample]
y_offset = np.array([5.25e-4, 0])  # just enough to separate the channel traces
x = two_meg_chans[1]
y = two_meg_chans[0].T + y_offset
lines = plt.plot(x, y)
plt.legend(lines, channel_names)
plt.show()
