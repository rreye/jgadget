// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.fft;

/**
 * Iterative radix-2 decimation-in-time complex FFT working directly on a strided line.
 *
 * <p>The bit-reversal permutation and the twiddle tables are computed once at construction and
 * only read afterwards, so an instance can be shared between threads and {@link #transform}
 * allocates nothing. The tables hold {@code cos(2 pi k / n)} and {@code sin(2 pi k / n)} for
 * {@code 0 <= k < n / 2}: exact at the multiples of {@code n / 4} and otherwise derived by
 * octant symmetry from {@code sin} and {@code cos} of an argument in {@code [0, pi / 4]}, so that
 * entries related by symmetry are bit-consistent.
 */
public final class Radix2Fft implements Fft1d {

    /** Largest number of lines of {@link #transformBlock}. */
    public static final int BLOCK = 64;

    private final int n;
    private final int[] rev;
    private final double[] cos;
    private final double[] sin;

    private Radix2Fft(int n) {
        this.n = n;
        this.rev = new int[n];
        int bits = Integer.numberOfTrailingZeros(n);
        for (int i = 0; i < n; i++) {
            rev[i] = bits == 0 ? 0 : Integer.reverse(i) >>> (32 - bits);
        }
        int half = n / 2;
        this.cos = new double[half];
        this.sin = new double[half];
        fillTwiddles(n, cos, sin);
    }

    /**
     * Creates a kernel of length {@code n}.
     *
     * @param n transform length, a power of two of at least 2
     * @return the kernel
     * @throws IllegalArgumentException if {@code n} is not a power of two of at least 2
     */
    public static Radix2Fft of(int n) {
        if (n < 2 || (n & (n - 1)) != 0) {
            throw new IllegalArgumentException("length must be a power of two >= 2: " + n);
        }
        return new Radix2Fft(n);
    }

    @Override
    public int length() {
        return n;
    }

    @Override
    public void transform(double[] a, int off, int stride, boolean forward) {
        final int step2 = 2 * stride;
        final int base = 2 * off;
        for (int i = 0; i < n; i++) {
            int r = rev[i];
            if (i < r) {
                int p = base + i * step2;
                int q = base + r * step2;
                double tr = a[p];
                double ti = a[p + 1];
                a[p] = a[q];
                a[p + 1] = a[q + 1];
                a[q] = tr;
                a[q + 1] = ti;
            }
        }
        final double sgn = forward ? -1.0 : 1.0;
        for (int len = 2; len <= n; len <<= 1) {
            final int half = len >> 1;
            final int tstep = n / len;
            for (int start = 0; start < n; start += len) {
                for (int j = 0; j < half; j++) {
                    double wr = cos[j * tstep];
                    double wi = sgn * sin[j * tstep];
                    int p = base + (start + j) * step2;
                    int q = base + (start + j + half) * step2;
                    double xr = a[q];
                    double xi = a[q + 1];
                    double tr = xr * wr - xi * wi;
                    double ti = xr * wi + xi * wr;
                    double ur = a[p];
                    double ui = a[p + 1];
                    a[q] = ur - tr;
                    a[q + 1] = ui - ti;
                    a[p] = ur + tr;
                    a[p + 1] = ui + ti;
                }
            }
        }
    }

    /**
     * Transforms several lines at once, with the operations of {@link #transform} on each of them, so
     * the results have the same bits. The loop over the lines is the inner one and has the real and the
     * imaginary parts in arrays of their own, which lets the JIT use vector instructions. Allocates
     * nothing.
     *
     * @param re      real parts: element {@code j} of line {@code b} at {@code re[j][b]}. The first
     *                {@code n} rows, which must be different arrays, change places in {@code re}; what
     *                they hold beyond {@code lines} is not defined afterwards
     * @param im      imaginary parts, likewise
     * @param lines   number of lines, in {@code [0, BLOCK]}
     * @param forward {@code true} for the sign {@code exp(-i...)}
     * @throws IllegalArgumentException if {@code lines} is out of range
     */
    public void transformBlock(double[][] re, double[][] im, int lines, boolean forward) {
        if (lines < 0 || lines > BLOCK) {
            throw new IllegalArgumentException("lines must be in [0, " + BLOCK + "]: " + lines);
        }
        for (int i = 0; i < n; i++) {
            int r = rev[i];
            if (i < r) {
                double[] t = re[i];
                re[i] = re[r];
                re[r] = t;
                t = im[i];
                im[i] = im[r];
                im[r] = t;
            }
        }
        final double sgn = forward ? -1.0 : 1.0;
        for (int len = 2; len <= n; len <<= 1) {
            final int half = len >> 1;
            final int tstep = n / len;
            for (int start = 0; start < n; start += len) {
                for (int j = 0; j < half; j++) {
                    int p = start + j;
                    int q = p + half;
                    butterflies(re[p], im[p], re[q], im[q], cos[j * tstep], sgn * sin[j * tstep], lines);
                }
            }
        }
    }

    /** One butterfly of each line; a method of its own so that the JIT compiles, and vectorizes, the loop alone. */
    private static void butterflies(double[] pr, double[] pi, double[] qr, double[] qi, double wr, double wi,
            int lines) {
        for (int b = 0; b < lines; b++) {
            double xr = qr[b];
            double xi = qi[b];
            double tr = xr * wr - xi * wi;
            double ti = xr * wi + xi * wr;
            double ur = pr[b];
            double ui = pi[b];
            qr[b] = ur - tr;
            qi[b] = ui - ti;
            pr[b] = ur + tr;
            pi[b] = ui + ti;
        }
    }

    /**
     * Fills {@code c[k] = cos(2 pi k / n)} and {@code s[k] = sin(2 pi k / n)} for
     * {@code 0 <= k < n / 2}. {@code StrictMath} makes the tables identical on every platform.
     */
    private static void fillTwiddles(int n, double[] c, double[] s) {
        final int half = n / 2;
        final int quarter = n / 4;
        final double unit = 2.0 * Math.PI / n;
        for (int k = 0; k < half; k++) {
            if (k == 0) {
                c[k] = 1.0;
                s[k] = 0.0;
            } else if (4 * k == n) {
                c[k] = 0.0;
                s[k] = 1.0;
            } else {
                // Here n >= 8, so n / 4 is an integer and every reduced index m is an integer
                // with m <= n / 8: the argument is always m * unit in [0, pi / 4].
                int octant = (int) (8L * k / n);
                int m;
                switch (octant) {
                    case 0 -> m = k;
                    case 1 -> m = quarter - k;
                    case 2 -> m = k - quarter;
                    default -> m = half - k;
                }
                double cm = StrictMath.cos(m * unit);
                double sm = StrictMath.sin(m * unit);
                switch (octant) {
                    case 0 -> {
                        c[k] = cm;
                        s[k] = sm;
                    }
                    case 1 -> {
                        c[k] = sm;
                        s[k] = cm;
                    }
                    case 2 -> {
                        c[k] = -sm;
                        s[k] = cm;
                    }
                    default -> {
                        c[k] = -cm;
                        s[k] = sm;
                    }
                }
            }
        }
    }
}
