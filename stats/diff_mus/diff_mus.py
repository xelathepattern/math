import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# Model:
# Pop 1 samples are drawn from N(m_1, s_1)
# Pop 2 samples are drawn from N(m_2, s_2)
# s_1, s_2 will be taken as fixed, calculated from the data
# We thus have a 2 dimensional space of hypotheses H(m_1, m_2)
# with likelihoods P(data|H(m_1, m_2)) =: P(data|m_1, m_2)
# We then will calculate P(data|H(m_1 - m_2 = delta) =: P(data|m_1-m_2=delta) 
# = \int_{m_1-m_2 = delta} P(data|m_1, m_2)

def make_data(m1,s1,n1, m2,s2,n2):
    pop1 = sp.stats.norm.rvs(size=n1)*s1 + m1
    pop2 = sp.stats.norm.rvs(size=n2)*s2 + m2
    np.savetxt("data/pop1.txt", pop1)
    np.savetxt("data/pop2.txt", pop2)
    

xs = np.loadtxt("data/pop1.txt")
ys = np.loadtxt("data/pop2.txt")

n1, n2 = len(xs), len(ys)

m1_est = xs.mean()
m2_est = ys.mean()
delta_est = m2_est - m1_est

s1 = np.std(xs)
s2 = np.std(ys)
sdelta = ( ((n1-1) * s1**2 + (n2-1) * s2**2) / (n1 + n2 - 2) )**.5

def likelihood(m1, m2):
    p1s = sp.stats.norm.pdf(xs, m1, s1)
    p2s = sp.stats.norm.pdf(ys, m2, s2)
    return np.prod(p1s, 1) * np.prod(p2s, 1)

def likelihood_of_diff(delta):
    m1_sigmas_to_integrate = 3
    num_integration_points = 50
    m1s = np.linspace(m1_est - m1_sigmas_to_integrate * s1, m1_est + m1_sigmas_to_integrate * s1, num_integration_points)
    m1s_T = m1s.reshape(-1,1)
    m2s_T = m1s_T + delta
    return sp.integrate.simpson(likelihood(m1s_T, m2s_T), m1s)


delta_sigmas_to_plot = 3
num_plot_points = 50
deltas, delta_step = np.linspace(delta_est - delta_sigmas_to_plot * sdelta, delta_est + delta_sigmas_to_plot * sdelta, num_plot_points, retstep=True)

likelihoods = np.vectorize(likelihood_of_diff)(deltas)
norm = sp.integrate.simpson(likelihoods, deltas)

tick_step_multiple = 5

fig, ax = plt.subplots()
ax.plot(deltas, likelihoods) 
ax.xaxis.set_major_locator(MultipleLocator(delta_step * tick_step_multiple))
fig.savefig("plots/likelihood_of_diff.png")

fig, ax = plt.subplots()
ax.plot(deltas,  likelihoods/norm)
ax.xaxis.set_major_locator(MultipleLocator(delta_step * tick_step_multiple))
fig.savefig("plots/norm_likelihood_of_diff.png")

norm_likelihood_interp = lambda x: np.interp(x, deltas, likelihoods/norm)


fig, ax = plt.subplots()
plt.scatter(np.full_like(xs, fill_value=0), xs, color="black", label="xs")
plt.scatter(np.full_like(ys, fill_value=0), ys, color="purple", label="ys")
plt.savefig("plots/scatterplot.png")
