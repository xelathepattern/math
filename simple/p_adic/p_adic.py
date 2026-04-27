rational = tuple[int, int]


def ext_eucl(a: int, b: int):
    # finds n, m, and gcd(a,b) s.t. n * a + m * b = gcd(a,b)
    r_0, s_0, t_0 = a, 1, 0
    r_1, s_1, t_1 = b, 0, 1
    r_2, s_2, t_2 = b, 0, 1
    while r_2 != 0:
        q_1: int = int(r_0//r_1)
        r_2: int = r_0 - q_1 * r_1
        s_2: int = s_0 - q_1 * s_1
        t_2: int = t_0 - q_1 * t_1

        if r_2 == 0:
            break

        r_0, s_0, t_0 = r_1, s_1, t_1
        r_1, s_1, t_1 = r_2, s_2, t_2

    gcd: int = r_1
    a_coeff, b_coeff = s_1, t_1
    a_quot, b_quot = t_2, s_2

    return a_coeff, b_coeff, gcd, a_quot, b_quot


def expand_remainder(remainder_frac: rational, p: int) -> tuple[int, rational]:
    # takes remainder_frac * p**k and returns x: int < p, new_remainder_frac
    # s.t. remainder_frac * p**k = x * p**k + new_remainder_frac * p**(k+1)

    n: int = remainder_frac[0]
    d: int = remainder_frac[1]

    # step one: find a, b such that a * d + b * p = 1
    # (we already know that d coprime to p)
    a, b, _, _, _ = ext_eucl(n, d)

    # now remainder_frac = p**k * n/d = p**k * (a*d + b*p)
    # = a*n p**k + p**(k+1) * b*n/d
    # now we divide a by p
    q: int = int(a//p)
    c: int = a % p

    # now remainder_frac = c * p**k + p**(k+1) (q + b * n / d)
    # q + bn/d = (qd + bn)/d is the new_remainder_frac and x is c
    x: int = c
    new_remainder_frac: rational = (q*d + b*n, d)

    return x, new_remainder_frac



