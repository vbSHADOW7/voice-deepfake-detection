"""dfd: voice deepfake detection toolkit."""

__version__ = "0.1.0"

BONAFIDE = 1  # label convention everywhere: 1 = bona fide (real), 0 = spoof
SPOOF = 0
SAMPLE_RATE = 16000
N_SAMPLES = 64600  # about 4 s, the AASIST input length
