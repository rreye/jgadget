// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from GSL 2.8 (integration/qag.c, qk.c, qk41.c, qpsrt.c, util.c, err.c),
// (c) the GSL authors (Brian Gough et al.), GPL, and used by Gadget-2 (c) Volker Springel.
package es.udc.gac.jgadget.numeric;

import java.util.Arrays;
import java.util.function.DoubleUnaryOperator;

/** Adaptive Gauss-Kronrod integration equivalent to {@code gsl_integration_qag} with {@code GSL_INTEG_GAUSS41}. */
public final class QagIntegrator {

    private static final double DBL_EPSILON = 2.2204460492503131e-16;
    private static final double DBL_MIN = 2.2250738585072014e-308;

    /** Abscissae of the 41-point Kronrod rule. */
    private static final double[] XGK = {
        0.998859031588277663838315576545863,
        0.993128599185094924786122388471320,
        0.981507877450250259193342994720217,
        0.963971927277913791267666131197277,
        0.940822633831754753519982722212443,
        0.912234428251325905867752441203298,
        0.878276811252281976077442995113078,
        0.839116971822218823394529061701521,
        0.795041428837551198350638833272788,
        0.746331906460150792614305070355642,
        0.693237656334751384805490711845932,
        0.636053680726515025452836696226286,
        0.575140446819710315342946036586425,
        0.510867001950827098004364050955251,
        0.443593175238725103199992213492640,
        0.373706088715419560672548177024927,
        0.301627868114913004320555356858592,
        0.227785851141645078080496195368575,
        0.152605465240922675505220241022678,
        0.076526521133497333754640409398838,
        0.000000000000000000000000000000000
    };

    /** Weights of the 20-point Gauss rule. */
    private static final double[] WG = {
        0.017614007139152118311861962351853,
        0.040601429800386941331039952274932,
        0.062672048334109063569506535187042,
        0.083276741576704748724758143222046,
        0.101930119817240435036750135480350,
        0.118194531961518417312377377711382,
        0.131688638449176626898494499748163,
        0.142096109318382051329298325067165,
        0.149172986472603746787828737001969,
        0.152753387130725850698084331955098
    };

    /** Weights of the 41-point Kronrod rule. */
    private static final double[] WGK = {
        0.003073583718520531501218293246031,
        0.008600269855642942198661787950102,
        0.014626169256971252983787960308868,
        0.020388373461266523598010231432755,
        0.025882133604951158834505067096153,
        0.031287306777032798958543119323801,
        0.036600169758200798030557240707211,
        0.041668873327973686263788305936895,
        0.046434821867497674720231880926108,
        0.050944573923728691932707670050345,
        0.055195105348285994744832372419777,
        0.059111400880639572374967220648594,
        0.062653237554781168025870122174255,
        0.065834597133618422111563556969398,
        0.068648672928521619345623411885368,
        0.071054423553444068305790361723210,
        0.073030690332786667495189417658913,
        0.074582875400499188986581418362488,
        0.075704497684556674659542775376617,
        0.076377867672080736705502835038061,
        0.076600711917999656445049901530102
    };

    private static final int N = 21;

    private QagIntegrator() {
    }

    /** Result of one Gauss-Kronrod evaluation: value, error estimate, integral of |f|, and of |f - mean|. */
    private record Qk(double result, double abserr, double resabs, double resasc) {
    }

    /** Sorted list of subintervals (GSL gsl_integration_workspace). */
    private static final class Workspace {
        final int limit;
        double[] alist;
        double[] blist;
        double[] rlist;
        double[] elist;
        int[] order;
        int size;
        int nrmax;
        int i;

        Workspace(int limit, double a, double b) {
            this.limit = limit;
            int cap = Math.min(limit, 64);
            alist = new double[cap];
            blist = new double[cap];
            rlist = new double[cap];
            elist = new double[cap];
            order = new int[cap];
            alist[0] = a;
            blist[0] = b;
        }

        void ensureCapacity(int n) {
            if (n > alist.length) {
                int cap = Math.min(limit, Math.max(n, alist.length * 2));
                alist = Arrays.copyOf(alist, cap);
                blist = Arrays.copyOf(blist, cap);
                rlist = Arrays.copyOf(rlist, cap);
                elist = Arrays.copyOf(elist, cap);
                order = Arrays.copyOf(order, cap);
            }
        }

        void update(double a1, double b1, double area1, double error1,
                double a2, double b2, double area2, double error2) {
            int iMax = i;
            int iNew = size;
            ensureCapacity(size + 1);
            if (error2 > error1) {
                alist[iMax] = a2; // blist[iMax] is already b2
                rlist[iMax] = area2;
                elist[iMax] = error2;
                alist[iNew] = a1;
                blist[iNew] = b1;
                rlist[iNew] = area1;
                elist[iNew] = error1;
            } else {
                blist[iMax] = b1; // alist[iMax] is already a1
                rlist[iMax] = area1;
                elist[iMax] = error1;
                alist[iNew] = a2;
                blist[iNew] = b2;
                rlist[iNew] = area2;
                elist[iNew] = error2;
            }
            size++;
            qpsrt();
        }

        void qpsrt() {
            int last = size - 1;
            int iNrmax = nrmax;
            int iMaxerr = order[iNrmax];

            if (last < 2) {
                order[0] = 0;
                order[1] = 1;
                i = iMaxerr;
                return;
            }

            double errmax = elist[iMaxerr];
            while (iNrmax > 0 && errmax > elist[order[iNrmax - 1]]) {
                order[iNrmax] = order[iNrmax - 1];
                iNrmax--;
            }

            int top = last < (limit / 2 + 2) ? last : limit - last + 1;

            int k = iNrmax + 1;
            while (k < top && errmax < elist[order[k]]) {
                order[k - 1] = order[k];
                k++;
            }
            order[k - 1] = iMaxerr;

            double errmin = elist[last];
            int j = top - 1;
            while (j > k - 2 && errmin >= elist[order[j]]) {
                order[j + 1] = order[j];
                j--;
            }
            order[j + 1] = last;

            iMaxerr = order[iNrmax];
            i = iMaxerr;
            nrmax = iNrmax;
        }

        double sumResults() {
            double sum = 0;
            for (int k = 0; k < size; k++) {
                sum += rlist[k];
            }
            return sum;
        }
    }

    /**
     * Integrates {@code f} over [a, b] with adaptive bisection and the 41-point Gauss-Kronrod rule.
     *
     * @throws IntegrationException wherever gsl_integration_qag would return an error status
     */
    public static double integrate(DoubleUnaryOperator f, double a, double b,
            double epsAbs, double epsRel, int limit) {
        Workspace ws = new Workspace(limit, a, b);

        if (epsAbs <= 0 && (epsRel < 50 * DBL_EPSILON || epsRel < 0.5e-28)) {
            throw new IntegrationException("tolerance cannot be achieved with given epsabs and epsrel");
        }

        Qk q0 = qk41(f, a, b);
        ws.size = 1;
        ws.rlist[0] = q0.result();
        ws.elist[0] = q0.abserr();

        double tolerance = Math.max(epsAbs, epsRel * Math.abs(q0.result()));
        double roundOff = 50 * DBL_EPSILON * q0.resabs();

        if (q0.abserr() <= roundOff && q0.abserr() > tolerance) {
            throw new IntegrationException("cannot reach tolerance because of roundoff error on first attempt");
        } else if ((q0.abserr() <= tolerance && q0.abserr() != q0.resasc()) || q0.abserr() == 0.0) {
            return q0.result();
        } else if (limit == 1) {
            throw new IntegrationException("a maximum of one iteration was insufficient");
        }

        double area = q0.result();
        double errsum = q0.abserr();
        int iteration = 1;
        int roundoffType1 = 0;
        int roundoffType2 = 0;
        int errorType = 0;

        do {
            // bisect the subinterval with the largest error estimate
            double ai = ws.alist[ws.i];
            double bi = ws.blist[ws.i];
            double ri = ws.rlist[ws.i];
            double ei = ws.elist[ws.i];

            double a1 = ai;
            double b1 = 0.5 * (ai + bi);
            double a2 = b1;
            double b2 = bi;

            Qk q1 = qk41(f, a1, b1);
            Qk q2 = qk41(f, a2, b2);

            double area12 = q1.result() + q2.result();
            double error12 = q1.abserr() + q2.abserr();

            errsum += error12 - ei;
            area += area12 - ri;

            if (q1.resasc() != q1.abserr() && q2.resasc() != q2.abserr()) {
                double delta = ri - area12;
                if (Math.abs(delta) <= 1.0e-5 * Math.abs(area12) && error12 >= 0.99 * ei) {
                    roundoffType1++;
                }
                if (iteration >= 10 && error12 > ei) {
                    roundoffType2++;
                }
            }

            tolerance = Math.max(epsAbs, epsRel * Math.abs(area));

            if (errsum > tolerance) {
                if (roundoffType1 >= 6 || roundoffType2 >= 20) {
                    errorType = 2; // round off error
                }
                // bad integrand behaviour at a point of the integration range
                if (subintervalTooSmall(a1, a2, b2)) {
                    errorType = 3;
                }
            }

            ws.update(a1, b1, q1.result(), q1.abserr(), a2, b2, q2.result(), q2.abserr());
            iteration++;
        } while (iteration < limit && errorType == 0 && errsum > tolerance);

        if (errsum <= tolerance) {
            return ws.sumResults();
        } else if (errorType == 2) {
            throw new IntegrationException("roundoff error prevents tolerance from being achieved");
        } else if (errorType == 3) {
            throw new IntegrationException("bad integrand behavior found in the integration interval");
        } else if (iteration == limit) {
            throw new IntegrationException("maximum number of subdivisions reached");
        }
        throw new IntegrationException("could not integrate function");
    }

    private static boolean subintervalTooSmall(double a1, double a2, double b2) {
        double tmp = (1 + 100 * DBL_EPSILON) * (Math.abs(a2) + 1000 * DBL_MIN);
        return Math.abs(a1) <= tmp && Math.abs(b2) <= tmp;
    }

    /** gsl_integration_qk with the 41-point rule. */
    private static Qk qk41(DoubleUnaryOperator f, double a, double b) {
        double[] fv1 = new double[N];
        double[] fv2 = new double[N];
        double center = 0.5 * (a + b);
        double halfLength = 0.5 * (b - a);
        double absHalfLength = Math.abs(halfLength);
        double fCenter = f.applyAsDouble(center);

        double resultGauss = 0; // n is odd: no center contribution to the Gauss rule
        double resultKronrod = fCenter * WGK[N - 1];
        double resultAbs = Math.abs(resultKronrod);

        for (int j = 0; j < (N - 1) / 2; j++) {
            int jtw = j * 2 + 1;
            double abscissa = halfLength * XGK[jtw];
            double fval1 = f.applyAsDouble(center - abscissa);
            double fval2 = f.applyAsDouble(center + abscissa);
            double fsum = fval1 + fval2;
            fv1[jtw] = fval1;
            fv2[jtw] = fval2;
            resultGauss += WG[j] * fsum;
            resultKronrod += WGK[jtw] * fsum;
            resultAbs += WGK[jtw] * (Math.abs(fval1) + Math.abs(fval2));
        }

        for (int j = 0; j < N / 2; j++) {
            int jtwm1 = j * 2;
            double abscissa = halfLength * XGK[jtwm1];
            double fval1 = f.applyAsDouble(center - abscissa);
            double fval2 = f.applyAsDouble(center + abscissa);
            fv1[jtwm1] = fval1;
            fv2[jtwm1] = fval2;
            resultKronrod += WGK[jtwm1] * (fval1 + fval2);
            resultAbs += WGK[jtwm1] * (Math.abs(fval1) + Math.abs(fval2));
        }

        double mean = resultKronrod * 0.5;
        double resultAsc = WGK[N - 1] * Math.abs(fCenter - mean);
        for (int j = 0; j < N - 1; j++) {
            resultAsc += WGK[j] * (Math.abs(fv1[j] - mean) + Math.abs(fv2[j] - mean));
        }

        double err = (resultKronrod - resultGauss) * halfLength;
        resultKronrod *= halfLength;
        resultAbs *= absHalfLength;
        resultAsc *= absHalfLength;

        return new Qk(resultKronrod, rescaleError(err, resultAbs, resultAsc), resultAbs, resultAsc);
    }

    private static double rescaleError(double errIn, double resultAbs, double resultAsc) {
        double err = Math.abs(errIn);
        if (resultAsc != 0 && err != 0) {
            double scale = Math.pow(200 * err / resultAsc, 1.5);
            err = scale < 1 ? resultAsc * scale : resultAsc;
        }
        if (resultAbs > DBL_MIN / (50 * DBL_EPSILON)) {
            double minErr = 50 * DBL_EPSILON * resultAbs;
            if (minErr > err) {
                err = minErr;
            }
        }
        return err;
    }
}
