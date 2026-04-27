r'''
Student's t test allows one to account for the fact that the variance of the population is not known beforehand.
Thus, the distribution of t = \frac{\bar{x}-\mu_0}{s_x/\sqrt{n}} 
[this is just a z-test but with the sample std used in place of the std]
is not normally distributed. The distribution of t for a sample size of n
is called the t distribution with n-1 degrees of freedom. 

There are already plots on the internet that compare the t distribution for various df values to 
a standard normal distribution, showing the expected convergence in the limit df \to \infty. 
However, these do not make it clear how much the difference affects hypothesis testing.

In hypothesis testing, one cares about the p-values calculated from statistics and their distributions. 
This program compares the p value obtained by doing a t test properly with the t distribution to doing a t test with the normal distribution.
The latter scenario is simply a z test but with the std taken by calculating a sample std - it's what a naive student would guess should happen.
Of course, in the limit of n \to \infty, these are identical.
'''

import scipy as sp
import numpy as np
import math

import matplotlib.pyplot as plt



def samp_mean(samps):
    return sum(samps)/len(samps)

def samp_std(samps, s_mean):
    acc = 0
    n = len(samps)
    for x_i in samps:
        acc += ((x_i-s_mean)**2)/n
    return (acc)**.5

def t_stat(samps, null_mean=0):
    n = len(samps)
    s_mean = samp_mean(samps)
    s_std = samp_std(samps, s_mean)
    t_stat = (s_mean-null_mean)/(s_std / (n**.5))
    return t_stat

def two_sided_hypothesis_test(stat, dist, shortcut_for_symmetry=True):
    abs_stat = abs(stat)
    if shortcut_for_symmetry:
        return 2*dist(-abs_stat)
    else:
        return dist(-abs_stat) + (1 - dist(abs_stat))

def compare_t_vs_z(samps): 
    stat = t_stat(samps)
    p_t = two_sided_hypothesis_test(stat, (lambda x: sp.stats.t.cdf(x, n-1)))
    p_z = two_sided_hypothesis_test(stat, sp.stats.norm.cdf),
    
    #note: p_t > p_z since the cdf for the t distribution is strictly larger than that for the standard normal for the region from -\infty to 0 (with equality at 0). thus 2*dist(-abs_stat) will be larger for the t distribution. 
    return p_t, p_z

def compare_t_vs_z_avg(sample_size, iters=10, store_results=False): 
    acc = 0
    results = []
    for _ in range(iters):
        samps = sp.stats.norm.rvs(size=sample_size) 
        p_t, p_z = compare_t_vs_z(samps)

        acc += math.log(p_t/p_z)
        if store_results:
            results.append([p_t, p_z])
    
    if store_results:
        return math.exp(acc/iters), results
    else:
        return math.exp(acc/iters)

n = 3
print(compare_t_vs_z_avg(n, store_results=True))


