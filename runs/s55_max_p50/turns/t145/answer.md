The per-horizon structure is low-rank. Rank 1 with a slightly more front-loaded profile (shift ratios .165/.336/.532/.723/.876/1.0 against the current .149/.308/.478/.652/.824/1.0) gives 0.1111 / 0.1106. Rank 2, which adds a contrast pattern (near-term negative, far-term positive), gives 0.1101 / 0.1095, essentially all of the free-fit gain. Against the v3a-style baseline (0.1142 / 0.1139) that is about −3.7% in simulated CRPS, so a two-pattern edit is worth building.

The x-path needs one pair of near-dead neurons per pattern, and I currently use only 984/316. I'll scan layer 19 for other neurons whose original contribution is negligible, using mean and maximum energy fractions over the stored activations of 24,576 window-flips.

```python
# Scan layer-19 MLP neurons for near-dead candidates (original function negligible): energy fractions and max activations
W0o_ = load_original('stacked_xf.19.ff0.weight').float().numpy()
W1c = W1o_.numpy() if hasattr(W1o_,'numpy') else np.asarray(W1o_)
colnorm = np.linalg.norm(W1c, axis=0)                      # (1280,) ff1 column norms (write magnitude per unit activation)
Hflat = HN.reshape(-1,1280)                                 # (24576,1280) activations
m_energy = ((Hflat@W1c.T)**2).sum(axis=1)                   # ||m||^2 per window-flip
contrib = (Hflat**2)*(colnorm**2)[None,:]                   # per-neuron energy (ignores cross terms)
frac_mean = contrib.mean(0)/m_energy.mean()
frac_max = (contrib/m_energy[:,None]).max(0)                # worst-case fraction of a window's MLP-output energy
amax = np.abs(Hflat).max(0); amean=np.abs(Hflat).mean(0)
order = np.argsort(frac_mean)
print('median frac_mean', np.median(frac_mean), ' sum', frac_mean.sum())
df_n = pd.DataFrame({'neuron':order[:25], 'frac_mean':frac_mean[order[:25]], 'frac_max':frac_max[order[:25]], 'mean|h|':amean[order[:25]], 'max|h|':amax[order[:25]], 'colnorm':colnorm[order[:25]], 'rownorm':np.linalg.norm(W0o_[order[:25]],axis=1)})
print(df_n.to_string(float_format=lambda v: f'{v:.2e}'))
```