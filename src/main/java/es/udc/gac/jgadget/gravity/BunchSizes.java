// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (allocate.c: allocate_commbuffers), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity;

/**
 * Number of export records the communication buffer of {@code BufferSize} MB holds for each
 * kernel (allocate.c:44-84). The C divisor is twice the request plus twice the result record
 * (both directions live in the same {@code CommBuffer}); only the force size is made even.
 */
public final class BunchSizes {

    /** Bytes of a density request (C {@code densdata_in}). */
    public static final int DENSITY_REQUEST_BYTES = 64;
    /** Bytes of a density result (C {@code densdata_out}). */
    public static final int DENSITY_RESULT_BYTES = 56;
    /** Bytes of a hydro request (C {@code hydrodata_in}). */
    public static final int HYDRO_REQUEST_BYTES = 112;
    /** Bytes of a hydro result (C {@code hydrodata_out}). */
    public static final int HYDRO_RESULT_BYTES = 40;

    /** Bytes of the C gravity request without {@code UNEQUALSOFTENINGS} (no {@code Type}). */
    private static final int FORCE_REQUEST_BYTES_EQUAL = 32;
    /** Bytes of the C gravity request with {@code UNEQUALSOFTENINGS}, and of every Java one. */
    private static final int FORCE_REQUEST_BYTES_UNEQUAL = 40;
    /** Bytes of the C {@code gravdata_index} (three ints). */
    private static final int FORCE_INDEX_BYTES = 12;

    private static final int MB = 1048576;

    private BunchSizes() {
    }

    /**
     * {@code BunchSizeForce} of the buffers Java uses: delegates to {@link ExportCodec#bunchSizeForce}, with the
     * 40-byte gravity record that Java always sends. Equal to {@code force(mb, true)}.
     */
    public static int force(int mb) {
        return ExportCodec.bunchSizeForce(mb);
    }

    /**
     * {@code BunchSizeForce} as C computes it for a given build: {@code mb * 2^20 / (12 + 2 * sizeof(gravdata_in))},
     * forced to even. In C, {@code gravdata_in} is 40 bytes with {@code UNEQUALSOFTENINGS} (it carries
     * {@code Type}: galaxy, cluster) and 32 bytes without it (gassphere, lcdm_gas); hence 68984 is the C value
     * with 5 MB for gassphere and 56986 for galaxy. Java always sends 40-byte records; the size only enters this
     * formula, not the message format. {@code Simulation} sizes the force exporter with it
     * ({@code UNEQUALSOFTENINGS} of the build options).
     *
     * @param unequalSoftenings whether the reference C build defines {@code UNEQUALSOFTENINGS}
     */
    public static int force(int mb, boolean unequalSoftenings) {
        int rec = unequalSoftenings ? FORCE_REQUEST_BYTES_UNEQUAL : FORCE_REQUEST_BYTES_EQUAL;
        int n = (int) ((long) mb * MB / (FORCE_INDEX_BYTES + 2 * rec));
        return n - (n % 2);
    }

    /** {@code BunchSizeDensity}: {@code mb * 2^20 / (2*64 + 2*56)}, not made even. */
    public static int density(int mb) {
        return (int) ((long) mb * MB / (2 * DENSITY_REQUEST_BYTES + 2 * DENSITY_RESULT_BYTES));
    }

    /** {@code BunchSizeHydro}: {@code mb * 2^20 / (2*112 + 2*40)}. */
    public static int hydro(int mb) {
        return (int) ((long) mb * MB / (2 * HYDRO_REQUEST_BYTES + 2 * HYDRO_RESULT_BYTES));
    }
}
