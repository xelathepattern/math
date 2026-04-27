from math import cos, sin, pi
import numpy as np
import matplotlib.pyplot as plt 


def plot_n(n, trials=10000, last_power=10):
    scale = np.tile(1/2**np.arange(1, last_power+1), (trials, 1)).T


    rng = np.random.default_rng()
    ks = rng.integers(low=0, high=n, size=(last_power, trials))

    xs = (np.cos(2 * pi * ks/n) * scale).sum(axis=0)
    ys = (np.sin(2*pi*ks/n) * scale).sum(axis=0)

    plt.subplots()
    plt.scatter(xs, ys, s=.1)
    
    plt.xlim(-1,1)
    plt.ylim(-1,1)
    fname=f"plots/{n}_{trials}_{last_power}.png"
    plt.savefig(fname)

def main():
    for n in range(3,10):
        plot_n(n)
    plot_n(100)


if __name__ == "__main__":
    main()
