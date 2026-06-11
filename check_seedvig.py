import scipy.io as sio
import numpy as np

fh = sio.loadmat("data/seed_vig/SEED-VIG/Forehead_EEG/EEG_Feature_5Bands/1_20151124_noon_2.mat")
lab = sio.loadmat("data/seed_vig/SEED-VIG/perclos_labels/1_20151124_noon_2.mat")

de = fh['de_movingAve']   # (4, 885, 5)
perclos = lab['perclos'].flatten()  # (885,)

print(f"de shape       : {de.shape}")
print(f"perclos shape  : {perclos.shape}")
print(f"perclos range  : {perclos.min():.3f} – {perclos.max():.3f}")
print(f"perclos mean   : {perclos.mean():.3f}")
print(f"de channel 0 sample: {de[0, :5, :]}")  # first 5 epochs, all 5 bands