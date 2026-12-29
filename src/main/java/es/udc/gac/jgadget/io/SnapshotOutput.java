// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (io.c: savepositions, write_file, fill_write_buffer), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.io;

import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA_MINUS1;

import es.udc.gac.jgadget.comm.ByteView;
import es.udc.gac.jgadget.comm.CommException;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterException;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.DriftKickTables;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.integrate.PmSteps;
import es.udc.gac.jgadget.particles.ParticleCodec;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.units.Units;
import java.io.IOException;
import java.nio.file.Path;
import java.util.function.Consumer;

/**
 * Snapshot output of a running simulation ({@code savepositions}): converts the internal state
 * into what io.c writes and hands it to the raw {@link SnapshotWriter}.
 *
 * <p>Conversions done here, as in {@code fill_write_buffer} and {@code write_file}:
 * <ul>
 *   <li>in a periodic run ({@link Parameters#periodicBox()} positive) each position is wrapped into
 *       {@code [0, BoxSize)} as in io.c:177-202; otherwise it is written as it is. C wraps {@code fp}, a
 *       {@code float*}, so the position is narrowed to float32 first and every {@code +=}/{@code -=} stores a
 *       float32 (the box is a double): a position just below {@code BoxSize} that rounds up to it is written
 *       as 0. The {@code LONG_X/Y/Z} box factors are not supported;</li>
 *   <li>velocities are predicted from the half-step kick to the current time and made peculiar:
 *       {@code (vel + gravAccel*dtGravKick) * sqrt(a3inv)}, with
 *       {@code dtGravKick = (tiCurrent - (tiBeg+tiEnd)/2) * Timebase_interval} (integer division)
 *       in Newtonian runs and
 *       {@code gravKickFactor(tiBeg, tiCurrent) - gravKickFactor(tiBeg, (tiBeg+tiEnd)/2)} in
 *       comoving ones, where {@code a3inv = 1/a^3} (1 if not comoving). In a TreePM run the long-range kick
 *       is added before the conversion, {@code (vel + gravAccel*dtGravKick + gravPM*dtGravKickPm) * sqrt(a3inv)},
 *       with {@code dtGravKickPm} from {@link PmSteps#gravKickPm} (io.c:155-161, 231-239; the PM term goes in
 *       its own loop after the gravity and hydro terms). As C's {@code fp} is a {@code float*}, each
 *       statement (gravity, PM if there is one, factor) is rounded to float32 (the statements of a gas particle
 *       are in the Gas paragraph below);</li>
 *   <li>the header takes {@code time}, the redshift ({@code 1/a - 1}, or 0 if not comoving),
 *       {@code BoxSize}, {@code Omega0}, {@code OmegaLambda} and {@code HubbleParam} from the
 *       parameter file, the mass table from the ICs ({@code All.MassTable}), the SFR, feedback,
 *       cooling, stellar-age and metals flags as 0, and {@code NumFilesPerSnapshot}.
 *       {@code flag_entropy_instead_u} is not set by C's write_file, so the value read from the
 *       IC header is kept;</li>
 *   <li>IDs are written as unsigned 32-bit integers (the bit pattern of the Java {@code int}).</li>
 * </ul>
 *
 * <p>Out of scope (optional blocks): the POT/ACCE/ENDT/TSTP blocks, which C only writes with
 * OUTPUTPOTENTIAL, OUTPUTACCELERATION, OUTPUTCHANGEOFENTROPY and OUTPUTTIMESTEP (so the PM part of ACCE is
 * not written either). SnapFormat 3 (HDF5) is not supported.
 *
 * <p>Gas: gas particles go first in the file and the U, RHO and HSML blocks hold
 * {@code header.npart[0]} values, written only if {@code npart[0] > 0} (io.c:823-825); RHO and HSML
 * are written as stored (float32) and U is recomputed from the entropic function {@code A} ({@code entropy})
 * and the density as in io.c:273-275 (see {@link #outputParticles}). The VEL of a gas particle also carries
 * the hydrodynamical kick, {@code (vel + gravAccel*dtGravKick + hydroAccel*dtHydroKick) * sqrt(a3inv)}
 * (io.c:209-246), with the integer midpoint {@code (tiBeg+tiEnd)/2}: {@code dtHydroKick} equals
 * {@code dtGravKick} in Newtonian runs and is {@code hydroKickFactor(tiBeg, tiCurrent) -
 * hydroKickFactor(tiBeg, (tiBeg+tiEnd)/2)} in comoving ones. {@code hydroAccel} is still sent on the
 * wire record of the gas particles, but VEL is already final (converted) when the records are sent, so the
 * writer does not read it. As in C ({@code fp} is a {@code float*}) the gas VEL is rounded to float32 after
 * each statement: {@code fp = Vel + GravAccel*dt}, {@code fp += HydroAccel*dt}, in a TreePM run
 * {@code fp += GravPM*dt_gravkick_pm}, and {@code fp *= sqrt(a3inv)} (io.c:208-242).
 */
public final class SnapshotOutput {

    /** Tag of the particle chunks sent to a file's writer task (io.c: TAG_PDATA). */
    static final int TAG_PDATA = 12;

    /**
     * Wire record of a gas particle: the {@link ParticleCodec} record, then entropy, density, hsml and hydroAccel[3].
     * It must follow {@code ParticleCodec.RECORD_BYTES}, because {@code pack} writes the codec record first and
     * the gas fields right after it. The codec record carries {@code gravPM} too; the writer ignores it, so the
     * snapshot files are unchanged (only the wire chunks are 24 bytes per particle larger).
     */
    private static final int GAS_RECORD = ParticleCodec.RECORD_BYTES + 6 * Double.BYTES;

    private SnapshotOutput() {
    }

    /**
     * Writes snapshot {@code number} as {@code <OutputDir><SnapshotFileBase>_%03d} (with
     * {@code .%d} per file if {@code NumFilesPerSnapshot > 1}) in format {@code SnapFormat}.
     * The particles are not modified.
     *
     * @param tiCurrent the integer time the particles have been drifted to ({@code All.Ti_Current})
     * @param time      the time or expansion factor at {@code tiCurrent} ({@code All.Time})
     * @param tables    the drift/kick tables; required if {@code timeline.comoving()}, else unused
     */
    public static void write(Parameters params, Particles p, IcInfo info, int number, int tiCurrent,
            double time, DriftKickTables tables, Timeline timeline) throws IOException {
        write(params, p, info, number, tiCurrent, null, time, tables, timeline);
    }

    /**
     * As {@link #write(Parameters, Particles, IcInfo, int, int, double, DriftKickTables, Timeline)} of a
     * TreePM run: the velocities also get the long-range kick {@code gravPM * dt_gravkick_pm}.
     *
     * @param pm the PM step state ({@code All.PM_Ti_begstep}, {@code All.PM_Ti_endstep}), or {@code null} for a
     *           run without PM
     */
    public static void write(Parameters params, Particles p, IcInfo info, int number, int tiCurrent,
            PmSteps pm, double time, DriftKickTables tables, Timeline timeline) throws IOException {
        boolean comoving = timeline.comoving();
        if (comoving && tables == null) {
            throw new IllegalArgumentException("comoving snapshot output needs the drift/kick tables");
        }
        int numFiles = params.getInt(Param.NumFilesPerSnapshot);
        GadgetHeader h = header(params, info, time, comoving, numFiles);
        Particles out = outputParticles(p, tiCurrent, pm, time, tables, timeline, minEgySpec(params, p),
                params.periodicBox());
        SnapshotWriter.write(params.getString(Param.OutputDir), params.getString(Param.SnapshotFileBase), number, numFiles,
                params.getInt(Param.SnapFormat), h, out);
    }

    /**
     * Collective snapshot output ({@code savepositions} and {@code write_file}, io.c:33-123 and 672-915).
     * Every rank converts its own particles as {@link #write(Parameters, Particles, IcInfo, int, int, double,
     * DriftKickTables, Timeline)} does and the per-type counts are allgathered. The files are assigned with
     * {@link DistributeFile} ({@code distribute_file(NumFilesPerSnapshot, 0, 0, NTask-1)}): the master task of
     * each group receives the converted particles of tasks {@code master+1..last}, by type and in task order, in
     * chunks of {@code BufferSize} MB ({@code ssend}/{@code recv}), and writes one file that holds, per type,
     * its own particles followed by those of each following task. Files are written in
     * {@code ceil(NumFilesPerSnapshot / NumFilesWrittenInParallel)} rounds, with a barrier on every rank after
     * each round. With one rank this is the serial path.
     *
     * <p>Differences from io.c: the writer receives whole particle records (one message per chunk carrying all
     * the fields) instead of one block at a time, and assembles the file's particles before writing it; the
     * per-file counts come from the allgathered counts, so C's {@code TAG_LOCALN}, {@code TAG_N} and
     * {@code TAG_NFORTHISTASK} messages and its empty chunks are not needed. The writer therefore holds the whole
     * file in memory (its own share plus the group's), while the other tasks need one chunk at a time. If writing
     * the file fails, the writer still takes part in the remaining barriers and every rank then throws an
     * {@link IOException} (one extra {@code allreduce} after the last round; C calls {@code endrun}). Gas
     * particles carry their {@code entropy}, {@code density}, {@code hsml} and {@code hydroAccel} on the wire.
     *
     * @throws ParameterException       on every rank, before any communication, if NumFilesPerSnapshot exceeds the
     *                                  number of ranks (io.c:50-55) or NumFilesWrittenInParallel is below 1
     * @throws IllegalArgumentException on every rank, before any communication, for a SnapFormat other than 1 and
     *                                  2 or a comoving run without {@code tables}
     */
    public static void write(Communicator c, Parameters params, Particles p, IcInfo info, int number,
            int tiCurrent, double time, DriftKickTables tables, Timeline timeline)
            throws IOException, ParameterException {
        write(c, params, p, info, number, tiCurrent, null, time, tables, timeline);
    }

    /**
     * As {@link #write(Communicator, Parameters, Particles, IcInfo, int, int, double, DriftKickTables,
     * Timeline)} of a TreePM run: the velocities also get the long-range kick {@code gravPM * dt_gravkick_pm}
     * ({@code pm == null}: no PM).
     */
    public static void write(Communicator c, Parameters params, Particles p, IcInfo info, int number,
            int tiCurrent, PmSteps pm, double time, DriftKickTables tables, Timeline timeline)
            throws IOException, ParameterException {
        long bufferBytes = (long) params.getInt(Param.BufferSize) * 1024 * 1024;
        int chunk = (int) Math.max(1, Math.min(Integer.MAX_VALUE / GAS_RECORD, bufferBytes / ParticleCodec.RECORD_BYTES));
        write(c, params, p, info, number, tiCurrent, pm, time, tables, timeline, chunk);
    }

    /**
     * As {@link #write(Communicator, Parameters, Particles, IcInfo, int, int, double, DriftKickTables,
     * Timeline)} with an explicit chunk size in particle records (tests).
     */
    static void write(Communicator c, Parameters params, Particles p, IcInfo info, int number, int tiCurrent,
            double time, DriftKickTables tables, Timeline timeline, int chunkRecords)
            throws IOException, ParameterException {
        write(c, params, p, info, number, tiCurrent, null, time, tables, timeline, chunkRecords, null);
    }

    /** As the overload with an explicit chunk size and a PM step state ({@code null}: no PM). */
    static void write(Communicator c, Parameters params, Particles p, IcInfo info, int number, int tiCurrent,
            PmSteps pm, double time, DriftKickTables tables, Timeline timeline, int chunkRecords)
            throws IOException, ParameterException {
        write(c, params, p, info, number, tiCurrent, pm, time, tables, timeline, chunkRecords, null);
    }

    /**
     * As the overload with an explicit chunk size; {@code writerObserver}, if not null, receives on each writer
     * task the assembled particles of its file just before the file is written (tests).
     */
    static void write(Communicator c, Parameters params, Particles p, IcInfo info, int number, int tiCurrent,
            double time, DriftKickTables tables, Timeline timeline, int chunkRecords,
            Consumer<Particles> writerObserver) throws IOException, ParameterException {
        write(c, params, p, info, number, tiCurrent, null, time, tables, timeline, chunkRecords, writerObserver);
    }

    /** As the overload with a writer observer and a PM step state ({@code null}: no PM). */
    static void write(Communicator c, Parameters params, Particles p, IcInfo info, int number, int tiCurrent,
            PmSteps pm, double time, DriftKickTables tables, Timeline timeline, int chunkRecords,
            Consumer<Particles> writerObserver) throws IOException, ParameterException {
        if (chunkRecords < 1) {
            throw new IllegalArgumentException("chunkRecords must be >= 1, got " + chunkRecords);
        }
        int nTask = c.size();
        int numFiles = params.getInt(Param.NumFilesPerSnapshot);
        if (numFiles < 1) {
            throw new IllegalArgumentException("numFiles must be >= 1, got " + numFiles);
        }
        if (nTask < numFiles) {
            throw new ParameterException(
                    "Fatal error.\nNumber of processors must be larger or equal than All.NumFilesPerSnapshot.");
        }
        int format = params.getInt(Param.SnapFormat);
        SnapshotWriter.checkFormat(format);
        int nfwip = params.getInt(Param.NumFilesWrittenInParallel);
        if (nfwip < 1) {
            throw new ParameterException("NumFilesWrittenInParallel must be at least 1, got " + nfwip);
        }
        boolean comoving = timeline.comoving();
        if (comoving && tables == null) {
            throw new IllegalArgumentException("comoving snapshot output needs the drift/kick tables");
        }
        if (nTask == 1) {
            write(params, p, info, number, tiCurrent, pm, time, tables, timeline);
            return;
        }
        int me = c.rank();

        Particles out = outputParticles(p, tiCurrent, pm, time, tables, timeline, minEgySpec(params, p),
                params.periodicBox());
        int[][] byType = SnapshotWriter.indicesByType(out);
        int[] local = new int[6];
        for (int t = 0; t < 6; t++) {
            local[t] = byType[t].length;
        }
        int[] counts = new int[6 * nTask];
        c.allgather(local, 6, counts);
        long[] total = new long[6];
        for (int task = 0; task < nTask; task++) {
            for (int t = 0; t < 6; t++) {
                total[t] += counts[6 * task + t];
            }
        }

        DistributeFile.Layout l = DistributeFile.of(me, nTask, numFiles);
        Path file = SnapshotWriter.fileName(params.getString(Param.OutputDir), params.getString(Param.SnapshotFileBase), number,
                numFiles, l.fileNr());
        int ngroups = numFiles / nfwip;
        if (numFiles % nfwip != 0) {
            ngroups++;
        }
        IOException failure = null;
        for (int gr = 0; gr < ngroups; gr++) {
            if (l.fileNr() / nfwip == gr) {
                if (me == l.masterTask()) {
                    Particles fileParticles = receiveGroup(c, out, byType, counts, l, chunkRecords);
                    GadgetHeader h = header(params, info, time, comoving, numFiles);
                    for (int t = 0; t < 6; t++) {
                        for (int task = l.masterTask(); task <= l.lastTask(); task++) {
                            h.npart[t] += counts[6 * task + t];
                        }
                        h.npartTotal[t] = total[t];
                    }
                    if (writerObserver != null) {
                        writerObserver.accept(fileParticles);
                    }
                    try {
                        SnapshotWriter.writeFile(file, format, h, fileParticles);
                    } catch (IOException e) {
                        failure = e;
                    }
                } else {
                    sendToWriter(c, out, byType, l.masterTask(), chunkRecords);
                }
            }
            c.barrier();
        }
        int[] failed = {failure != null ? 1 : 0};
        int[] anyFailed = new int[1];
        c.allreduce(failed, anyFailed, 1, ReduceOp.MAX);
        if (failure != null) {
            throw failure;
        }
        if (anyFailed[0] != 0) {
            throw new IOException("snapshot " + number + ": writing failed on another task");
        }
    }

    /** Wire size of one particle of type {@code t}. */
    private static int recordBytes(int t) {
        return t == 0 ? GAS_RECORD : ParticleCodec.RECORD_BYTES;
    }

    /** A non-writer task of a group: its particles, by type, in chunks of at most {@code chunk} records. */
    static void sendToWriter(Communicator c, Particles out, int[][] byType, int master, int chunk) {
        byte[] buf = null;
        for (int t = 0; t < 6; t++) {
            int n = byType[t].length;
            int rec = recordBytes(t);
            for (int s = 0; s < n; s += chunk) {
                int pc = Math.min(chunk, n - s);
                if (buf == null || buf.length < pc * rec) {
                    buf = new byte[Math.min(chunk, n) * rec];
                }
                for (int k = 0; k < pc; k++) {
                    pack(out, byType[t][s + k], t, buf, k * rec);
                }
                c.ssend(buf, 0, pc * rec, master, TAG_PDATA);
            }
        }
    }

    /**
     * The writer task of a group: the particles of the file, per type its own ones and then those received
     * from tasks {@code master+1..last} in task order.
     */
    static Particles receiveGroup(Communicator c, Particles out, int[][] byType, int[] counts,
            DistributeFile.Layout l, int chunk) {
        int[] npart = new int[6];
        int n = 0;
        for (int t = 0; t < 6; t++) {
            for (int task = l.masterTask(); task <= l.lastTask(); task++) {
                npart[t] += counts[6 * task + t];
            }
            n += npart[t];
        }
        Particles file = Particles.allocate(n, npart[0]);
        file.setCounts(n, npart[0]);
        byte[] one = new byte[GAS_RECORD];
        byte[] buf = null;
        int k = 0;
        for (int t = 0; t < 6; t++) {
            int rec = recordBytes(t);
            for (int i : byType[t]) {
                pack(out, i, t, one, 0);
                unpack(file, k++, t, one, 0);
            }
            for (int task = l.masterTask() + 1; task <= l.lastTask(); task++) {
                int cnt = counts[6 * task + t];
                for (int s = 0; s < cnt; s += chunk) {
                    int pc = Math.min(chunk, cnt - s);
                    if (buf == null || buf.length < pc * rec) {
                        buf = new byte[Math.min(chunk, cnt) * rec];
                    }
                    int got = c.recv(buf, 0, pc * rec, task, TAG_PDATA);
                    if (got != pc * rec) {
                        throw new CommException("snapshot chunk from task " + task + ": expected " + pc * rec
                                + " bytes, got " + got);
                    }
                    for (int j = 0; j < pc; j++) {
                        unpack(file, k++, t, buf, j * rec);
                    }
                }
            }
        }
        return file;
    }

    private static void pack(Particles p, int i, int type, byte[] buf, int off) {
        ParticleCodec.pack(p, i, buf, off);
        if (type == 0) {
            int g = off + ParticleCodec.RECORD_BYTES;
            ByteView.putDouble(buf, g, p.entropy()[i]);
            ByteView.putDouble(buf, g + 8, p.density()[i]);
            ByteView.putDouble(buf, g + 16, p.hsml()[i]);
            for (int k = 0; k < 3; k++) {
                ByteView.putDouble(buf, g + 24 + 8 * k, p.hydroAccel()[3 * i + k]);
            }
        }
    }

    private static void unpack(Particles p, int i, int type, byte[] buf, int off) {
        ParticleCodec.unpack(p, i, buf, off);
        if (type == 0) {
            int g = off + ParticleCodec.RECORD_BYTES;
            p.entropy()[i] = ByteView.getDouble(buf, g);
            p.density()[i] = ByteView.getDouble(buf, g + 8);
            p.hsml()[i] = ByteView.getDouble(buf, g + 16);
            for (int k = 0; k < 3; k++) {
                p.hydroAccel()[3 * i + k] = ByteView.getDouble(buf, g + 24 + 8 * k);
            }
        }
    }

    /** The header fields filled by {@code write_file} (the writer adds the particle counts). */
    private static GadgetHeader header(Parameters params, IcInfo info, double time, boolean comoving,
            int numFiles) {
        GadgetHeader h = new GadgetHeader();
        System.arraycopy(info.massTable(), 0, h.mass, 0, 6);
        h.time = time;
        h.redshift = comoving ? 1.0 / time - 1 : 0;
        h.numFiles = numFiles;
        h.boxSize = params.getDouble(Param.BoxSize);
        h.omega0 = params.getDouble(Param.Omega0);
        h.omegaLambda = params.getDouble(Param.OmegaLambda);
        h.hubbleParam = params.getDouble(Param.HubbleParam);
        h.flagEntropyInsteadU = info.flagEntropyInsteadU();
        return h;
    }

    /** {@code All.MinEgySpec} from the parameters (only needed, and only derived, if there is gas). */
    private static double minEgySpec(Parameters params, Particles p) {
        return p.gasCount() > 0 ? Units.from(params).minEgySpec() : 0;
    }

    /** The periodic wrapping of IO_POS (io.c:182-201) on C's {@code float} values. */
    private static void wrapPositions(double[] pos, int len, double boxSize) {
        for (int j = 0; j < len; j++) {
            float x = (float) pos[j];
            while (x < 0) {
                x = (float) (x + boxSize);
            }
            while (x >= boxSize) {
                x = (float) (x - boxSize);
            }
            pos[j] = x;
        }
    }

    /**
     * A copy of the particles with the positions of IO_POS, the velocities of {@code fill_write_buffer} (IO_VEL) and, for
     * gas, the internal energy of IO_U (io.c:273-275, non-ISOTHERM_EQS) in the {@code entropy} array of the copy:
     * {@code max(minEgySpec, A / (gamma-1) * (rho * a3inv)^(gamma-1))}, with {@code Math.pow}. The velocities of
     * the gas particles (the first {@code gasCount}) include the hydro kick; with {@code pm != null} all the
     * velocities include the long-range kick, added after the gravity (and hydro) kick and before the factor
     * {@code sqrt(a3inv)} (io.c:231-239). With or without PM, each statement is followed by a float32 store.
     * With {@code periodicBox > 0} the positions of the copy are wrapped (io.c:177-202).
     */
    private static Particles outputParticles(Particles p, int tiCurrent, PmSteps pm, double time,
            DriftKickTables tables, Timeline timeline, double minEgySpec, double periodicBox) {
        int n = p.count();
        int gas = p.gasCount();
        Particles out = Particles.allocate(n, gas);
        out.setCounts(n, gas);
        System.arraycopy(p.pos(), 0, out.pos(), 0, 3 * n);
        if (periodicBox > 0) {
            wrapPositions(out.pos(), 3 * n, periodicBox);
        }
        System.arraycopy(p.mass(), 0, out.mass(), 0, n);
        System.arraycopy(p.id(), 0, out.id(), 0, n);
        System.arraycopy(p.type(), 0, out.type(), 0, n);
        System.arraycopy(p.density(), 0, out.density(), 0, gas);
        System.arraycopy(p.hsml(), 0, out.hsml(), 0, gas);
        System.arraycopy(p.hydroAccel(), 0, out.hydroAccel(), 0, 3 * gas);

        boolean comoving = timeline.comoving();
        double a3inv = comoving ? 1 / (time * time * time) : 1;
        double[] entropy = p.entropy();
        double[] rho = p.density();
        double[] uOut = out.entropy();
        for (int i = 0; i < gas; i++) {
            uOut[i] = Math.max(minEgySpec, entropy[i] / GAMMA_MINUS1 * Math.pow(rho[i] * a3inv, GAMMA_MINUS1));
        }
        double sqrtA3inv = comoving ? Math.sqrt(1 / (time * time * time)) : 1;
        double[] vel = p.vel();
        double[] acc = p.gravAccel();
        double[] hydroAccel = p.hydroAccel();
        double[] gravPm = p.gravPM();
        // io.c:155-161: dt_gravkick_pm, the same for every particle
        double dtGravKickPm = pm != null ? pm.gravKickPm(tiCurrent) : 0;
        double[] v = out.vel();
        for (int i = 0; i < n; i++) {
            int tiBeg = p.tiBegStep()[i];
            int tiMid = (tiBeg + p.tiEndStep()[i]) / 2;
            double dtGravKick = comoving
                    ? tables.gravKickFactor(tiBeg, tiCurrent) - tables.gravKickFactor(tiBeg, tiMid)
                    : (tiCurrent - tiMid) * timeline.timebaseInterval();
            if (i < gas) {
                // gas, io.c:208-242: C's fp is a float*, so each statement (=, +=, +=, *=) stores a float32
                double dtHydroKick = comoving
                        ? tables.hydroKickFactor(tiBeg, tiCurrent) - tables.hydroKickFactor(tiBeg, tiMid)
                        : (tiCurrent - tiMid) * timeline.timebaseInterval();
                for (int k = 0; k < 3; k++) {
                    double vk = (float) (vel[3 * i + k] + acc[3 * i + k] * dtGravKick);
                    vk = (float) (vk + hydroAccel[3 * i + k] * dtHydroKick);
                    if (pm != null) {
                        vk = (float) (vk + gravPm[3 * i + k] * dtGravKickPm);
                    }
                    v[3 * i + k] = (float) (vk * sqrtA3inv);
                }
            } else {
                // io.c:228-242: fp is a float*, so each statement (=, += with PM, *=) stores a float32
                for (int k = 0; k < 3; k++) {
                    double vk = (float) (vel[3 * i + k] + acc[3 * i + k] * dtGravKick);
                    if (pm != null) {
                        vk = (float) (vk + gravPm[3 * i + k] * dtGravKickPm);
                    }
                    v[3 * i + k] = (float) (vk * sqrtA3inv);
                }
            }
        }
        return out;
    }
}
