import matplotlib.pyplot as plt


class Poly:
    def __init__(self, coeffs):
        self.coeffs = coeffs
        self.n = len(coeffs) - 1

    def __str__(self):
        return str(self.coeffs)

    def __repr__(self):
        return f"Poly({str(self.coeffs)})"

    def __len__(self):
        return len(self.coeffs)

    def __call__(self, x):
        acc = 0
        for i in range(self.n):
            acc += self.coeffs[self.n-i]
            acc *= x
        acc += self.coeffs[0]
        return acc

    def __add__(self, other):
        bigger = self.coeffs
        if isinstance(other, type(self)):
            smaller = other.coeffs
        elif hasattr(other, "__getitem__"):
            smaller = other
        else:
            out = [coeff for coeff in bigger]
            out[0] += other
            return Poly(out)

        if len(smaller) > len(bigger):
            _temp = bigger
            bigger = smaller
            smaller = _temp

        out = [biggeri for biggeri in bigger]
        for i in range(len(smaller)):
            out[i] += smaller[i]
        return Poly(out)

    def __mul__(self, other):
        if isinstance(other, type(self)):
            other_coeffs = other.coeffs
        elif hasattr(other, "__getitem__"):
            other_coeffs = other
        else:
            out = [coeff * other for coeff in self.coeffs]
            return Poly(out)

        out_n = self.n + len(other_coeffs)-1
        out = [0 for _ in range(out_n+1)]
        for n in range(out_n+1):
            for i in range(n+1):
                if i > self.n:
                    break
                if n-i > len(other_coeffs)-1:
                    continue
                out[n] += self.coeffs[i] * other_coeffs[n-i]
        return Poly(out)

    def __rmul__(self, other):
        return self * other

    def __mod__(self, other):
        if isinstance(other, type(self)):
            other_coeffs = other.coeffs
        elif hasattr(other, "__getitem__"):
            other_coeffs = other
        else:
            out = [coeff % other for coeff in self.coeffs]
            return Poly(out)

        


p = Poly([1,2,3])
q = Poly([4,5])
q2 = q*q
plus = p+q
times = 2*p*q+7
evald = times(2)
