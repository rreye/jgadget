// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (allvars.h: sph_particle_data, read_ic.c, restart.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.particles;

import es.udc.gac.jgadget.restart.StateIo;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

/**
 * Structure-of-arrays particle store (replaces Gadget-2's {@code P[]} and {@code SphP[]}).
 *
 * <p>Memory layout:
 * <ul>
 *   <li>Three-component vectors ({@link #pos()}, {@link #vel()}, {@link #gravAccel()}, {@link #gravPM()})
 *       are interleaved in a single array of length {@code 3*capacity}: component {@code k} of
 *       particle {@code i} is {@code pos[3*i+k]}.</li>
 *   <li>Scalars ({@link #mass()}, {@link #id()}, {@link #type()}) are separate arrays of
 *       length {@code capacity}.</li>
 *   <li>Gas arrays ({@link #entropy()}, {@link #density()}, {@link #hsml()}, ...) have length
 *       {@code sphCapacity} (vectors {@link #hydroAccel()}, {@link #velPred()}, {@link #rot()}:
 *       {@code 3*sphCapacity}) and are indexed by the particle index. Gas particles occupy the
 *       indices {@code [0, gasCount)}, as in Gadget-2. Wire order of the gas fields (SphCodec):
 *       entropy, density, hsml, pressure, dtEntropy, divVel, curlVel, dhsmlDensityFactor,
 *       maxSignalVel, left, right, numNgb, hydroAccel[3], velPred[3], rot[3] (21 doubles).</li>
 * </ul>
 * Physics code may iterate directly over the exposed arrays. All floating-point data is
 * double precision.
 */
public final class Particles {

    private final int capacity;
    private final int sphCapacity;
    private int count;
    private int gasCount;

    private final double[] pos;
    private final double[] vel;
    private final double[] gravAccel;
    private final double[] gravPM;
    private final double[] mass;
    private final int[] id;
    private final byte[] type;

    private final int[] tiBegStep;
    private final int[] tiEndStep;
    private final double[] gravCost;
    private final double[] oldAcc;

    private final double[] entropy;
    private final double[] density;
    private final double[] hsml;
    private final double[] pressure;
    private final double[] dtEntropy;
    private final double[] divVel;
    private final double[] curlVel;
    private final double[] dhsmlDensityFactor;
    private final double[] maxSignalVel;
    private final double[] left;
    private final double[] right;
    private final double[] numNgb;
    private final double[] hydroAccel;
    private final double[] velPred;
    private final double[] rot;
    /** Gas arrays grouped once at construction so that swap/copyGas do not allocate. */
    private final double[][] scalarGas;
    private final double[][] vectorGas;
    /** Work space of {@link #permute}, allocated by its first use. */
    private Scratch scratch;

    /** One field of every particle. */
    private static final class Scratch {
        private final double[] doubles;
        private final int[] ints;
        private final byte[] bytes;

        private Scratch(int particles) {
            doubles = new double[3 * particles];
            ints = new int[particles];
            bytes = new byte[particles];
        }
    }

    private Particles(int maxPart, int maxPartSph) {
        this.capacity = maxPart;
        this.sphCapacity = maxPartSph;
        this.pos = new double[3 * maxPart];
        this.vel = new double[3 * maxPart];
        this.gravAccel = new double[3 * maxPart];
        this.gravPM = new double[3 * maxPart];
        this.mass = new double[maxPart];
        this.id = new int[maxPart];
        this.type = new byte[maxPart];
        this.tiBegStep = new int[maxPart];
        this.tiEndStep = new int[maxPart];
        this.gravCost = new double[maxPart];
        this.oldAcc = new double[maxPart];
        this.entropy = new double[maxPartSph];
        this.density = new double[maxPartSph];
        this.hsml = new double[maxPartSph];
        this.pressure = new double[maxPartSph];
        this.dtEntropy = new double[maxPartSph];
        this.divVel = new double[maxPartSph];
        this.curlVel = new double[maxPartSph];
        this.dhsmlDensityFactor = new double[maxPartSph];
        this.maxSignalVel = new double[maxPartSph];
        this.left = new double[maxPartSph];
        this.right = new double[maxPartSph];
        this.numNgb = new double[maxPartSph];
        this.hydroAccel = new double[3 * maxPartSph];
        this.velPred = new double[3 * maxPartSph];
        this.rot = new double[3 * maxPartSph];
        this.scalarGas = new double[][] {entropy, density, hsml, pressure, dtEntropy, divVel, curlVel,
            dhsmlDensityFactor, maxSignalVel, left, right, numNgb};
        this.vectorGas = new double[][] {hydroAccel, velPred, rot};
    }

    /** Allocates a store for up to {@code maxPart} particles, of which {@code maxPartSph} may be gas. */
    public static Particles allocate(int maxPart, int maxPartSph) {
        if (maxPart < 0 || maxPartSph < 0) {
            throw new IllegalArgumentException(
                    "capacities must be non-negative: maxPart=" + maxPart + ", maxPartSph=" + maxPartSph);
        }
        return new Particles(maxPart, maxPartSph);
    }

    /** {@code All.MaxPart = All.PartAllocFactor * (All.TotNumPart / NTask)}, integer division as in read_ic.c:344. */
    public static int maxPart(double partAllocFactor, long totNumPart, int nTask) {
        return (int) (partAllocFactor * (totNumPart / nTask));
    }

    public int capacity() {
        return capacity;
    }

    public int sphCapacity() {
        return sphCapacity;
    }

    public int count() {
        return count;
    }

    public int gasCount() {
        return gasCount;
    }

    /** Sets the number of local particles and of gas particles (the first {@code gasCount} indices). */
    public void setCounts(int count, int gasCount) {
        if (count < 0 || gasCount < 0) {
            throw new IllegalArgumentException(
                    "counts must be non-negative: count=" + count + ", gasCount=" + gasCount);
        }
        if (count > capacity) {
            throw new IllegalArgumentException("count " + count + " exceeds capacity " + capacity);
        }
        if (gasCount > sphCapacity) {
            throw new IllegalArgumentException("gasCount " + gasCount + " exceeds sphCapacity " + sphCapacity);
        }
        if (gasCount > count) {
            throw new IllegalArgumentException("gasCount " + gasCount + " exceeds count " + count);
        }
        this.count = count;
        this.gasCount = gasCount;
    }

    /**
     * Writes the counts and every field of the local particles, as {@code restart.c} does with {@code P[]} and
     * {@code SphP[]}. The capacities are not written: they follow from {@code PartAllocFactor}.
     */
    public void writeState(DataOutput out) throws IOException {
        out.writeInt(count);
        out.writeInt(gasCount);
        for (double[] a : new double[][] {pos, vel, gravAccel, gravPM}) {
            StateIo.writeDoubles(out, a, 3 * count);
        }
        for (double[] a : new double[][] {mass, gravCost, oldAcc}) {
            StateIo.writeDoubles(out, a, count);
        }
        for (int[] a : new int[][] {id, tiBegStep, tiEndStep}) {
            StateIo.writeInts(out, a, count);
        }
        out.write(type, 0, count);
        for (double[] a : scalarGas) {
            StateIo.writeDoubles(out, a, gasCount);
        }
        for (double[] a : vectorGas) {
            StateIo.writeDoubles(out, a, 3 * gasCount);
        }
    }

    /**
     * Reads what {@link #writeState} wrote into a new store, whose capacities may differ from those of the store
     * written.
     *
     * @param maxPart    {@code All.MaxPart} of this run
     * @param maxPartSph {@code All.MaxPartSph} of this run
     * @throws IOException if the particles do not fit ({@code endrun(22)}, {@code endrun(222)}), or if the capacities
     *     do not fit in an array
     */
    public static Particles readState(DataInput in, int maxPart, int maxPartSph) throws IOException {
        int count = in.readInt();
        int gasCount = in.readInt();
        if (count > maxPart) {
            throw new IOException("PartAllocFactor is too small to load the restart file: it holds " + count
                    + " particles, more than MaxPart=" + maxPart);
        }
        if (gasCount > maxPartSph) {
            throw new IOException("PartAllocFactor is too small to load the restart file: it holds " + gasCount
                    + " gas particles, more than MaxPartSph=" + maxPartSph);
        }
        if (Math.max(maxPart, maxPartSph) > Integer.MAX_VALUE / 3) {
            throw new IOException("PartAllocFactor is too large: MaxPart=" + maxPart + ", MaxPartSph=" + maxPartSph);
        }
        Particles p = allocate(maxPart, maxPartSph);
        p.setCounts(count, gasCount);
        for (double[] a : new double[][] {p.pos, p.vel, p.gravAccel, p.gravPM}) {
            StateIo.readDoubles(in, a, 3 * count);
        }
        for (double[] a : new double[][] {p.mass, p.gravCost, p.oldAcc}) {
            StateIo.readDoubles(in, a, count);
        }
        for (int[] a : new int[][] {p.id, p.tiBegStep, p.tiEndStep}) {
            StateIo.readInts(in, a, count);
        }
        in.readFully(p.type, 0, count);
        for (double[] a : p.scalarGas) {
            StateIo.readDoubles(in, a, gasCount);
        }
        for (double[] a : p.vectorGas) {
            StateIo.readDoubles(in, a, 3 * gasCount);
        }
        return p;
    }

    public double[] pos() {
        return pos;
    }

    /**
     * Velocities ({@code P[i].Vel}). Inside the simulation these are the internal velocities: in
     * comoving runs the canonical {@code a^2 dx/dt}, i.e. the snapshot/IC value
     * {@code sqrt(a) dx/dt} multiplied by {@code a^(3/2)} when the simulation is created; and, in
     * every run, they are the velocities of the last half-step kick, not predicted to the drifted
     * positions. {@link es.udc.gac.jgadget.io.SnapshotOutput} converts them back to the file
     * convention.
     */
    public double[] vel() {
        return vel;
    }

    public double[] gravAccel() {
        return gravAccel;
    }

    /**
     * Long-range (PM) gravitational acceleration, interleaved ({@code P[i].GravPM}); zero until a
     * PM force is computed. Unlike Gadget-2, which allocates it only with {@code PMGRID}, the array
     * is always allocated here (24 extra bytes per particle of capacity), for simplicity.
     */
    public double[] gravPM() {
        return gravPM;
    }

    public double[] mass() {
        return mass;
    }

    public int[] id() {
        return id;
    }

    public byte[] type() {
        return type;
    }

    /** Start of the particle's current integer time step ({@code P[i].Ti_begstep}). */
    public int[] tiBegStep() {
        return tiBegStep;
    }

    /** End of the particle's current integer time step ({@code P[i].Ti_endstep}). */
    public int[] tiEndStep() {
        return tiEndStep;
    }

    /** Interaction count of the last force evaluation ({@code P[i].GravCost}). */
    public double[] gravCost() {
        return gravCost;
    }

    /** Magnitude of the previous acceleration ({@code P[i].OldAcc}), for the relative opening criterion. */
    public double[] oldAcc() {
        return oldAcc;
    }

    /**
     * Thermal state ({@code SphP[i].Entropy}). Dual meaning, as in Gadget-2: until init.c:153 it
     * holds the specific internal energy {@code u} read from the IC file; from there on it holds
     * the entropic function {@code A = (gamma-1) u / rho^(gamma-1)}.
     */
    public double[] entropy() {
        return entropy;
    }

    public double[] density() {
        return density;
    }

    public double[] hsml() {
        return hsml;
    }

    /** Pressure ({@code SphP[i].Pressure}). */
    public double[] pressure() {
        return pressure;
    }

    /** Rate of change of the entropic function ({@code SphP[i].DtEntropy}). */
    public double[] dtEntropy() {
        return dtEntropy;
    }

    /** Velocity divergence ({@code SphP[i].DivVel}). */
    public double[] divVel() {
        return divVel;
    }

    /** Velocity curl magnitude ({@code SphP[i].CurlVel}). */
    public double[] curlVel() {
        return curlVel;
    }

    /** Correction factor for variable smoothing lengths ({@code SphP[i].DhsmlDensityFactor}). */
    public double[] dhsmlDensityFactor() {
        return dhsmlDensityFactor;
    }

    /** Maximum signal velocity ({@code SphP[i].MaxSignalVel}). */
    public double[] maxSignalVel() {
        return maxSignalVel;
    }

    /** Lower bracket of the smoothing-length search ({@code SphP[i].Left}). */
    public double[] left() {
        return left;
    }

    /** Upper bracket of the smoothing-length search ({@code SphP[i].Right}). */
    public double[] right() {
        return right;
    }

    /** Neighbour number found in the density loop ({@code SphP[i].NumNgb}). */
    public double[] numNgb() {
        return numNgb;
    }

    /** Hydrodynamical acceleration, interleaved ({@code SphP[i].HydroAccel}). */
    public double[] hydroAccel() {
        return hydroAccel;
    }

    /** Predicted velocity, interleaved ({@code SphP[i].VelPred}). */
    public double[] velPred() {
        return velPred;
    }

    /** Velocity curl vector, interleaved ({@code SphP[i].Rot}). */
    public double[] rot() {
        return rot;
    }

    /** Copies every gas field of particle slot {@code from} into slot {@code to} (both must be gas). */
    public void copyGas(int from, int to) {
        if (from < 0 || from >= gasCount || to < 0 || to >= gasCount) {
            throw new IllegalArgumentException(
                    "copyGas index out of gas range [0, " + gasCount + "): from=" + from + ", to=" + to);
        }
        for (double[] a : scalarGas) {
            a[to] = a[from];
        }
        for (double[] a : vectorGas) {
            System.arraycopy(a, 3 * from, a, 3 * to, 3);
        }
    }

    /**
     * Exchanges particles {@code i} and {@code j} in every common array, and in the gas arrays
     * when both are gas particles (index below {@link #gasCount()}).
     *
     * @throws IllegalArgumentException if {@code i} or {@code j} is outside {@code [0, count)}, or
     *     if exactly one of the two is a gas particle
     */
    public void swap(int i, int j) {
        if (i < 0 || i >= count || j < 0 || j >= count) {
            throw new IllegalArgumentException(
                    "swap index out of range [0, " + count + "): i=" + i + ", j=" + j);
        }
        boolean gasI = i < gasCount;
        boolean gasJ = j < gasCount;
        if (gasI != gasJ) {
            throw new IllegalArgumentException("cannot swap a gas particle with a non-gas particle: i=" + i
                    + " (gas=" + gasI + "), j=" + j + " (gas=" + gasJ + "), gasCount=" + gasCount);
        }
        swapVec(pos, i, j);
        swapVec(vel, i, j);
        swapVec(gravAccel, i, j);
        swapVec(gravPM, i, j);
        double m = mass[i];
        mass[i] = mass[j];
        mass[j] = m;
        int d = id[i];
        id[i] = id[j];
        id[j] = d;
        byte t = type[i];
        type[i] = type[j];
        type[j] = t;
        int b = tiBegStep[i];
        tiBegStep[i] = tiBegStep[j];
        tiBegStep[j] = b;
        int e = tiEndStep[i];
        tiEndStep[i] = tiEndStep[j];
        tiEndStep[j] = e;
        swapScalar(gravCost, i, j);
        swapScalar(oldAcc, i, j);
        if (gasI) {
            for (double[] a : scalarGas) {
                swapScalar(a, i, j);
            }
            for (double[] a : vectorGas) {
                swapVec(a, i, j);
            }
        }
    }

    /**
     * Reorders the particles {@code [lo, lo + order.length)}: slot {@code lo + k} receives, in every common
     * array and, if they are gas, in the gas arrays, what slot {@code order[k]} held before the call. Each array
     * is gathered in the new order and copied back.
     *
     * @param lo    first slot of the range
     * @param order a permutation of the slots of the range; only read. A repeated slot is not detected
     * @throws IllegalArgumentException if the range is not inside {@code [0, count)} or has both gas and other
     *     particles, or if {@code order} names a slot outside the range; nothing has moved then
     */
    public void permute(int lo, int[] order) {
        int hi = lo + order.length;
        if (lo < 0 || hi > count) {
            throw new IllegalArgumentException("range [" + lo + ", " + hi + ") outside [0, " + count + ")");
        }
        if (lo < gasCount && hi > gasCount) {
            throw new IllegalArgumentException("range [" + lo + ", " + hi + ") has gas and non-gas particles: gasCount="
                    + gasCount);
        }
        // the slots before `from` and from `to` on stay where they are
        int from = -1;
        int to = 0;
        for (int k = 0; k < order.length; k++) {
            if (order[k] < lo || order[k] >= hi) {
                throw new IllegalArgumentException("order[" + k + "] = " + order[k] + " outside [" + lo + ", "
                        + hi + ")");
            }
            if (order[k] != lo + k) {
                from = from < 0 ? k : from;
                to = k + 1;
            }
        }
        if (from < 0) {
            return;
        }
        if (scratch == null) {
            scratch = new Scratch(capacity);
        }
        permuteVec(pos, lo, order, from, to);
        permuteVec(vel, lo, order, from, to);
        permuteVec(gravAccel, lo, order, from, to);
        permuteVec(gravPM, lo, order, from, to);
        permuteScalar(mass, lo, order, from, to);
        permuteInt(id, lo, order, from, to);
        byte[] b = scratch.bytes;
        for (int k = from; k < to; k++) {
            b[k] = type[order[k]];
        }
        System.arraycopy(b, from, type, lo + from, to - from);
        permuteInt(tiBegStep, lo, order, from, to);
        permuteInt(tiEndStep, lo, order, from, to);
        permuteScalar(gravCost, lo, order, from, to);
        permuteScalar(oldAcc, lo, order, from, to);
        if (lo < gasCount) {
            for (double[] a : scalarGas) {
                permuteScalar(a, lo, order, from, to);
            }
            for (double[] a : vectorGas) {
                permuteVec(a, lo, order, from, to);
            }
        }
    }

    private void permuteVec(double[] a, int lo, int[] order, int from, int to) {
        double[] t = scratch.doubles;
        for (int k = from; k < to; k++) {
            int src = 3 * order[k];
            t[3 * k] = a[src];
            t[3 * k + 1] = a[src + 1];
            t[3 * k + 2] = a[src + 2];
        }
        System.arraycopy(t, 3 * from, a, 3 * (lo + from), 3 * (to - from));
    }

    private void permuteScalar(double[] a, int lo, int[] order, int from, int to) {
        double[] t = scratch.doubles;
        for (int k = from; k < to; k++) {
            t[k] = a[order[k]];
        }
        System.arraycopy(t, from, a, lo + from, to - from);
    }

    private void permuteInt(int[] a, int lo, int[] order, int from, int to) {
        int[] t = scratch.ints;
        for (int k = from; k < to; k++) {
            t[k] = a[order[k]];
        }
        System.arraycopy(t, from, a, lo + from, to - from);
    }

    private static void swapVec(double[] a, int i, int j) {
        for (int k = 0; k < 3; k++) {
            double t = a[3 * i + k];
            a[3 * i + k] = a[3 * j + k];
            a[3 * j + k] = t;
        }
    }

    private static void swapScalar(double[] a, int i, int j) {
        double t = a[i];
        a[i] = a[j];
        a[j] = t;
    }
}
