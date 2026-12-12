"""Heading ring: the first counter. A bump of activity on a ring of 72 direction units.

Turning is a rotation of the ring. Its generator G = -d/da (shift along the ring) is
diagonal in the Fourier basis, so exp(delta * G) multiplies harmonic k by exp(-i k delta).
That makes a turn of any angle, including fractions of a unit, an exact matrix exponential.

Angle convention used everywhere in Next: 0 = the direction the creature faced at birth
("north" of its own frame), clockwise positive, so a right turn is about +pi/2.
"""

import numpy as np


class HeadingRing:
    def __init__(self, n=72, kappa=8.0):
        self.n, self.kappa = n, kappa
        self.pref = np.arange(n) * 2 * np.pi / n
        self.k = np.fft.fftfreq(n, d=1.0 / n)  # integer harmonics 0, 1, ..., -1
        self.set(0.0)

    def bump(self, theta):
        return np.exp(self.kappa * (np.cos(self.pref - theta) - 1.0))

    def set(self, theta):
        """Landmark reset: snap the bump to an angle."""
        self.r = self.bump(theta)

    def rotate(self, delta):
        """Efference copy of a turn: r <- exp(delta * G) r, done in the Fourier basis."""
        f = np.fft.fft(self.r)
        self.r = np.real(np.fft.ifft(f * np.exp(-1j * self.k * delta)))

    @property
    def vector(self):
        return (self.r * np.exp(1j * self.pref)).sum()

    @property
    def angle(self):
        return float(np.angle(self.vector))

    @property
    def sharpness(self):
        """1 for a perfect bump, lower when the bump smears."""
        return float(abs(self.vector) / self.r.sum())


def wrap(a):
    """Angle into (-pi, pi]."""
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def unit(theta):
    """Direction vector for an angle, in grid coordinates where y grows downward."""
    return np.array([np.sin(theta), -np.cos(theta)])
