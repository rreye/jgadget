// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from fdlibm (s_erf.c, erfc), (c) 1993 Sun Microsystems, Inc.
/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunSoft, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */
package es.udc.gac.jgadget.gravity.pm;

/**
 * The complementary error function, a port of {@code erfc} from fdlibm {@code s_erf.c}
 * (netlib.org/fdlibm/s_erf.c). It keeps the coefficients, the branches and the integer
 * comparisons on the high word of the argument of the C source, and uses {@link StrictMath#exp}
 * (itself fdlibm) for the exponentials, so the result is deterministic across platforms. It is
 * the function Gadget-2 evaluates in the PM Green's function kernel and in the short-range
 * force table.
 */
public final class Erfc {

    private static final double tiny = 1e-300;
    private static final double half = 5.00000000000000000000e-01;
    private static final double one = 1.00000000000000000000e+00;
    private static final double two = 2.00000000000000000000e+00;

    // c = (float)0.84506291151
    private static final double erx = 8.45062911510467529297e-01;
    // Coefficients for approximation to erf on [0,0.84375]
    // fdlibm also defines efx here, but only erf (not ported) uses it
    private static final double pp0 = 1.28379167095512558561e-01;
    private static final double pp1 = -3.25042107247001499370e-01;
    private static final double pp2 = -2.84817495755985104766e-02;
    private static final double pp3 = -5.77027029648944159157e-03;
    private static final double pp4 = -2.37630166566501626084e-05;
    private static final double qq1 = 3.97917223959155352819e-01;
    private static final double qq2 = 6.50222499887672944485e-02;
    private static final double qq3 = 5.08130628187576562776e-03;
    private static final double qq4 = 1.32494738004321644526e-04;
    private static final double qq5 = -3.96022827877536812320e-06;
    // Coefficients for approximation to erf in [0.84375,1.25]
    private static final double pa0 = -2.36211856075265944077e-03;
    private static final double pa1 = 4.14856118683748331666e-01;
    private static final double pa2 = -3.72207876035701323847e-01;
    private static final double pa3 = 3.18346619901161753674e-01;
    private static final double pa4 = -1.10894694282396677476e-01;
    private static final double pa5 = 3.54783043256182359371e-02;
    private static final double pa6 = -2.16637559486879084300e-03;
    private static final double qa1 = 1.06420880400844228286e-01;
    private static final double qa2 = 5.40397917702171048937e-01;
    private static final double qa3 = 7.18286544141962662868e-02;
    private static final double qa4 = 1.26171219808761642112e-01;
    private static final double qa5 = 1.36370839120290507362e-02;
    private static final double qa6 = 1.19844998467991074170e-02;
    // Coefficients for approximation to erfc in [1.25,1/0.35]
    private static final double ra0 = -9.86494403484714822705e-03;
    private static final double ra1 = -6.93858572707181764372e-01;
    private static final double ra2 = -1.05586262253232909814e+01;
    private static final double ra3 = -6.23753324503260060396e+01;
    private static final double ra4 = -1.62396669462573470355e+02;
    private static final double ra5 = -1.84605092906711035994e+02;
    private static final double ra6 = -8.12874355063065934246e+01;
    private static final double ra7 = -9.81432934416914548592e+00;
    private static final double sa1 = 1.96512716674392571292e+01;
    private static final double sa2 = 1.37657754143519042600e+02;
    private static final double sa3 = 4.34565877475229228821e+02;
    private static final double sa4 = 6.45387271733267880336e+02;
    private static final double sa5 = 4.29008140027567833386e+02;
    private static final double sa6 = 1.08635005541779435134e+02;
    private static final double sa7 = 6.57024977031928170135e+00;
    private static final double sa8 = -6.04244152148580987438e-02;
    // Coefficients for approximation to erfc in [1/.35,28]
    private static final double rb0 = -9.86494292470009928597e-03;
    private static final double rb1 = -7.99283237680523006574e-01;
    private static final double rb2 = -1.77579549177547519889e+01;
    private static final double rb3 = -1.60636384855821916062e+02;
    private static final double rb4 = -6.37566443368389627722e+02;
    private static final double rb5 = -1.02509513161107724954e+03;
    private static final double rb6 = -4.83519191608651397019e+02;
    private static final double sb1 = 3.03380607434824582924e+01;
    private static final double sb2 = 3.25792512996573918826e+02;
    private static final double sb3 = 1.53672958608443695994e+03;
    private static final double sb4 = 3.19985821950859553908e+03;
    private static final double sb5 = 2.55305040643316442583e+03;
    private static final double sb6 = 4.74528541206955367215e+02;
    private static final double sb7 = -2.24409524465858183362e+01;

    private Erfc() {
    }

    /** High word of the IEEE 754 representation of {@code x}, as {@code __HI(x)} in fdlibm. */
    private static int highWord(double x) {
        return (int) (Double.doubleToRawLongBits(x) >>> 32);
    }

    /** {@code x} with the low word set to zero, as {@code __LO(z) = 0} in fdlibm. */
    private static double clearLowWord(double x) {
        return Double.longBitsToDouble(Double.doubleToRawLongBits(x) & 0xFFFFFFFF00000000L);
    }

    /** Returns erfc(x) = 1 - erf(x), accurate to a few ulp over the whole range of {@code double}. */
    public static double erfc(double x) {
        int hx = highWord(x);
        int ix = hx & 0x7fffffff;
        double r;
        double s;
        double y;
        double z;
        double rr;
        double ss;
        double p;
        double q;
        if (ix >= 0x7ff00000) {
            // erfc(nan) = nan, erfc(+-inf) = 0, 2
            return (double) ((hx >>> 31) << 1) + one / x;
        }

        if (ix < 0x3feb0000) {
            // |x| < 0.84375
            if (ix < 0x3c700000) {
                // |x| < 2**-56
                return one - x;
            }
            z = x * x;
            r = pp0 + z * (pp1 + z * (pp2 + z * (pp3 + z * pp4)));
            s = one + z * (qq1 + z * (qq2 + z * (qq3 + z * (qq4 + z * qq5))));
            y = r / s;
            if (hx < 0x3fd00000) {
                // x < 1/4
                return one - (x + x * y);
            } else {
                r = x * y;
                r += (x - half);
                return half - r;
            }
        }
        if (ix < 0x3ff40000) {
            // 0.84375 <= |x| < 1.25
            s = Math.abs(x) - one;
            p = pa0 + s * (pa1 + s * (pa2 + s * (pa3 + s * (pa4 + s * (pa5 + s * pa6)))));
            q = one + s * (qa1 + s * (qa2 + s * (qa3 + s * (qa4 + s * (qa5 + s * qa6)))));
            if (hx >= 0) {
                z = one - erx;
                return z - p / q;
            } else {
                z = erx + p / q;
                return one + z;
            }
        }
        if (ix < 0x403c0000) {
            // |x| < 28
            x = Math.abs(x);
            s = one / (x * x);
            if (ix < 0x4006DB6D) {
                // |x| < 1/.35 ~ 2.857143
                rr = ra0 + s * (ra1 + s * (ra2 + s * (ra3 + s * (ra4 + s * (ra5 + s * (ra6 + s * ra7))))));
                ss = one + s * (sa1 + s * (sa2 + s * (sa3 + s * (sa4 + s * (sa5 + s * (sa6 + s * (sa7 + s * sa8)))))));
            } else {
                // |x| >= 1/.35 ~ 2.857143
                if (hx < 0 && ix >= 0x40180000) {
                    return two - tiny; // x < -6
                }
                rr = rb0 + s * (rb1 + s * (rb2 + s * (rb3 + s * (rb4 + s * (rb5 + s * rb6)))));
                ss = one + s * (sb1 + s * (sb2 + s * (sb3 + s * (sb4 + s * (sb5 + s * (sb6 + s * sb7))))));
            }
            z = clearLowWord(x);
            r = StrictMath.exp(-z * z - 0.5625) * StrictMath.exp((z - x) * (z + x) + rr / ss);
            if (hx > 0) {
                return r / x;
            } else {
                return two - r / x;
            }
        } else {
            if (hx > 0) {
                return tiny * tiny;
            } else {
                return two - tiny;
            }
        }
    }
}
