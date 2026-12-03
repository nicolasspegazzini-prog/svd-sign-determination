"""
run_noise_floor.py -- one-shot regeneration of noise_floor.txt.

Same computation as noise_floor() in run_benchmark.py (40 realisations of the
zero-amplitude matrix, noise seed 99, concentration seed 7, mean fourth
singular value), extracted so that the artefact regenerates without the full
primary-sweep run (run_benchmark.py).  Also prints the ratio to the true operator norm
||E||_2 = sigma (sqrt(n) + sqrt(m)) quoted in the Implementation section.
"""
import numpy as np
from synthetic import realisation, NOISE_SD, N_OBS, N_CH
from resolution import noise_operator_norm
from run_benchmark import noise_floor, K

floor = noise_floor()
E = noise_operator_norm(NOISE_SD, N_OBS, N_CH)
with open("noise_floor.txt", "w") as fh:
    fh.write(f"{floor:.4f}\n")
print(f"noise floor s{K+1} at zero amplitude = {floor:.4f}   ||E||_2 = {E:.3f}   ratio {floor/E:.3f}")
