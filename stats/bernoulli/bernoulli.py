import numpy as np
import scipy as sp
import matplotlib.pyplot as plt

# Model:
# Draws from a bernoulli distribution with probability p.

def make_data(p,n):
    trials = sp.stats.bernoulli.rvs(p,size=n)
    np.savetxt("data/trials.txt", trials)

def likelihood(p, n, yeses):
    nos = n - yeses
    return p**yeses * (1-p)**nos

def logistic(logodd):
    return 1/(1 + np.exp(-logodd))

def logit(p):
    return np.log(p/(1-p))

trials = np.loadtxt("data/trials.txt")

n = len(trials)
yeses = np.sum(trials)

p_est = yeses/n
s_est = np.std(trials)/(n**.5)

p_sigmas_to_plot = 3
num_plot_points = 100

eps = 1e-4
p_low = np.max([p_est - p_sigmas_to_plot * s_est, 0+eps])
p_high = np.min([p_est + p_sigmas_to_plot * s_est, 1-eps])

logodd_low = logit(p_low)
logodd_high = logit(p_high)

logodds = np.linspace(logodd_low, logodd_high, num_plot_points)
ps = logistic(logodds)

likelihoods = likelihood(ps, n, yeses)
norm = sp.integrate.simpson(likelihoods, ps)

fig, ax = plt.subplots()
ax.plot(ps, likelihoods)
ax.set_title("$p_{MLE} = " + f"{p_est:.3f}, " + f"s = {s_est:.3f}" + "$")
fig.savefig("plots/likelihood.png")

fig, ax = plt.subplots()
ax.plot(ps, likelihoods/norm)
ax.set_title("$p_{MLE} = " + f"{p_est:.3f}, " + f"s = {s_est:.3f}" + "$")
fig.savefig("plots/norm_likelihood.png")
