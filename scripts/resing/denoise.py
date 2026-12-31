"""Gentle spectral cleaning: lowers what stays below the voice in every band; keeps consonants and breath."""
import numpy as np, librosa
from scipy.ndimage import minimum_filter1d, uniform_filter1d, median_filter
def denoise(x,sr,most=14.,over=1.6,win=1.5,tail=.0):
    n=2048 if sr>30000 else 1024; h=n//4; S=librosa.stft(x,n_fft=n,hop_length=h); P=abs(S)**2
    fps=sr/h; sm=uniform_filter1d(P,int(.06*fps)|1,axis=1)
    noise=uniform_filter1d(minimum_filter1d(sm,int(win*fps)|1,axis=1),int(win*fps)|1,axis=1)*over*1.5   # noise floor that follows the song
    if tail:  # what is left of louder sound just before: reverb
        d=int(.05*fps); late=np.zeros_like(P); g=10**(-60/10/(tail*fps))
        acc=np.zeros(P.shape[0])
        for t in range(d,P.shape[1]): acc=np.maximum(acc*g,sm[:,t-d]); late[:,t]=acc*.12
        noise=np.maximum(noise,late)
    post=sm/(noise+1e-14); gain=np.clip(1-1/np.maximum(post,1e-3),0,1)**.5; gain=np.maximum(gain,10**(-most/20)); gain=median_filter(gain,(3,3)); gain=uniform_filter1d(gain,3,axis=1)
    return librosa.istft(S*gain,hop_length=h,length=len(x)).astype('float32')
