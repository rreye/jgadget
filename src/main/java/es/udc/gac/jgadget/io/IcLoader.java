// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (read_ic.c: read_ic, read_file, find_files, distribute_file), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.io;

import static es.udc.gac.jgadget.units.PhysicalConstants.BOLTZMANN;
import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA_MINUS1;
import static es.udc.gac.jgadget.units.PhysicalConstants.HYDROGEN_MASSFRAC;
import static es.udc.gac.jgadget.units.PhysicalConstants.PROTONMASS;

import es.udc.gac.jgadget.comm.ByteView;
import es.udc.gac.jgadget.comm.CommException;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterException;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.particles.ParticleCodec;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.units.Units;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Reads the initial conditions, or the snapshot to start from, named by {@code InitCondFile}: serially
 * ({@link #load(Parameters)}, one process reads every file) or collectively
 * ({@link #load(Communicator, Parameters, boolean)}, read_ic.c's distributed reading).
 *
 * <p>Differences from read_ic.c: the header {@code BoxSize} is ignored (the parameter rules);
 * {@code U} is stored unconverted in {@link Particles#entropy()} (it becomes the entropic function in init.c),
 * whatever {@code flagEntropyInsteadU} says.
 *
 * <p>Both modes read POS, VEL, ID, MASS and U, and raise every gas U to {@code MinEgySpec} (read_ic.c:145-146).
 * They differ, as in C, in the rest:
 * <ul>
 *   <li>Initial conditions ({@code RestartFlag == 0}): the blocks after U (RHO, HSML, ...) are not read, so
 *       {@link Particles#density()} and {@link Particles#hsml()} start at 0, and {@code InitGasTemp > 0} fills the
 *       gas whose U is 0 before the minimum is applied (read_ic.c:116-143).
 *   <li>Snapshot ({@code fromSnapshot}, {@code RestartFlag == 2}): RHO and HSML are also read, into
 *       {@link Particles#density()} and {@link Particles#hsml()}, and a file with gas must have both;
 *       {@code InitGasTemp} is not used. The later blocks are not read (C discards their values). The time of
 *       the header is left in {@link LoadedIcs#header()} for the caller.
 * </ul>
 */
public final class IcLoader {

    private IcLoader() {
    }

    /** MPI tags of read_ic.c (tags.h). */
    static final int TAG_HEADER = 11;
    static final int TAG_PDATA = 12;

    private static final int RECORD = ParticleCodec.RECORD_BYTES;
    /** find_files broadcast: status int, number of files, then the 256-byte header. */
    private static final int FIND_BYTES = 8 + GadgetHeader.SIZE;
    /** Per-file header message of read_file: status int, then the 256-byte header. */
    private static final int HEADER_BYTES = 4 + GadgetHeader.SIZE;

    /** Serial reading of all files on the calling process (no communication). */
    public static LoadedIcs load(Parameters params) throws IOException {
        return loadSerial(params, false);
    }

    /**
     * Collective reading of the initial conditions (read_ic.c: {@code read_ic}, {@code read_file},
     * {@code find_files}). With one rank it is {@link #load(Parameters)}. Otherwise rank 0 finds the files and
     * broadcasts the header of the first one; while there are more files than ranks every rank reads one extra
     * file alone ({@code while(rest_files > NTask)}); the remaining files go to the groups of
     * {@link DistributeFile}, whose master reads its file and sends every task of the group, by type, its share
     * ({@code n/ntask}, one more for the first {@code n%ntask}, in file order) in chunks of {@code BufferSize} MB.
     * Each file read goes in front of the particles read before (read_file's gap at {@code N_gas}).
     * Reading groups follow {@code NumFilesWrittenInParallel}, with a barrier between them.
     *
     * <p>Masses: as in C ({@code All.MassTable} is set once, from the first file a task reads), every rank applies
     * the mass table of the first file it read to the types with a non-zero table entry, and returns that table.
     * The MASS block itself is parsed with each file's own header. With consistent files this equals the serial
     * loader, which uses the table of file 0.
     *
     * <p>Gas: the per-type split is that of the other types, and the gas of each read goes after the gas read
     * before it while the other types go in front (read_file's {@code memmove} at {@code N_gas}), so the gas is
     * always first. The gas U travels with the records of its chunk, and so do the density and smoothing length
     * of a snapshot.
     *
     * <p>The local store has capacity {@code MaxPart = PartAllocFactor * (TotNumPart / NTask)} and
     * {@code MaxPartSph = PartAllocFactor * (TotN_gas / NTask)}.
     *
     * <p>Failures are collective: a file that its reader cannot read, or more particles than {@code MaxPart} on
     * a rank, is raised on every rank. A failing reader still sends its group the header status (the group skips
     * that file) and every rank takes part in every barrier; then one {@code allreduce} of the status, before the
     * local store is allocated, tells every rank whether some rank failed, and the lowest failing rank broadcasts
     * its message. That rank rethrows its own exception; the others throw an {@link IOException} quoting it. (C
     * calls {@code endrun}, which aborts the job, from the failing rank.)
     *
     * @throws ParameterException when NumFilesWrittenInParallel < 1
     */
    public static LoadedIcs load(Communicator c, Parameters params) throws IOException, ParameterException {
        return load(c, params, false);
    }

    /**
     * As {@link #load(Communicator, Parameters)}, choosing what is read: with {@code fromSnapshot} the files are a
     * snapshot to start from ({@code RestartFlag 2}), otherwise initial conditions ({@code RestartFlag 0}). See
     * the class comment for the differences. A file with gas but without RHO or HSML is then a reader failure
     * like any other: it is raised on every rank.
     */
    public static LoadedIcs load(Communicator c, Parameters params, boolean fromSnapshot)
            throws IOException, ParameterException {
        return load(c, params, chunkRecords(params.getInt(Param.BufferSize)), fromSnapshot);
    }

    /**
     * Particle records per chunk of a {@code BufferSize} in MB, limited so that a chunk of the longest gas records
     * still fits an {@code int} number of bytes.
     */
    static int chunkRecords(int bufferSizeMb) {
        long bufferBytes = (long) bufferSizeMb * 1024 * 1024;
        return (int) Math.max(1, Math.min(Integer.MAX_VALUE / (RECORD + gasBytes(true)), bufferBytes / RECORD));
    }

    /** Bytes a gas particle adds to its record in a chunk: U and, from a snapshot, density and smoothing length. */
    private static int gasBytes(boolean fromSnapshot) {
        return (fromSnapshot ? 3 : 1) * Double.BYTES;
    }

    /** As {@link #load(Communicator, Parameters)} with an explicit chunk size in particle records (tests). */
    static LoadedIcs load(Communicator c, Parameters params, int chunkRecords)
            throws IOException, ParameterException {
        return load(c, params, chunkRecords, false);
    }

    /** As {@link #load(Communicator, Parameters, boolean)} with an explicit chunk size (tests). */
    static LoadedIcs load(Communicator c, Parameters params, int chunkRecords, boolean fromSnapshot)
            throws IOException, ParameterException {
        if (chunkRecords < 1) {
            throw new IllegalArgumentException("chunkRecords must be >= 1, got " + chunkRecords);
        }
        if (c.size() == 1) {
            return loadSerial(params, fromSnapshot);
        }
        String name = params.getString(Param.InitCondFile);
        int format = params.getInt(Param.ICFormat);
        if (format != 1 && format != 2) {
            throw new GadgetFormatException("ICFormat " + format + " is not supported (only 1 and 2)");
        }
        int nfwip = params.getInt(Param.NumFilesWrittenInParallel);
        if (nfwip < 1) {
            throw new ParameterException("NumFilesWrittenInParallel must be at least 1, got " + nfwip);
        }
        int nTask = c.size();
        int me = c.rank();

        // find_files: rank 0 looks for the files and broadcasts the header (status first, so nobody hangs)
        byte[] found = new byte[FIND_BYTES];
        IOException findFailure = null;
        if (me == 0) {
            try {
                Found f = find(name, format);
                putInt(found, 0, 0);
                putInt(found, 4, f.numFiles());
                encode(f.header(), found, 8);
            } catch (IOException e) {
                findFailure = e;
                putInt(found, 0, 1);
            }
        }
        c.bcast(found, 0, FIND_BYTES, 0);
        if (findFailure != null) {
            throw findFailure;
        }
        if (getInt(found, 0) != 0) {
            throw new IOException("rank 0 could not find or open the initial conditions '" + name + "'");
        }
        int numFiles = getInt(found, 4);
        GadgetHeader header = decode(found, 8);
        if (header.numFiles <= 1) {
            for (int t = 0; t < 6; t++) {
                header.npartTotal[t] = header.npart[t];
            }
        }
        long totGas = header.npartTotal[0];
        long tot = 0;
        for (long n : header.npartTotal) {
            tot += n;
        }
        double factor = params.getDouble(Param.PartAllocFactor);
        Reader rd = new Reader(c, format, chunkRecords, fromSnapshot, Particles.maxPart(factor, tot, nTask),
                Particles.maxPart(factor, totGas, nTask));

        int rest = numFiles;
        while (rest > nTask) {
            Path file = Path.of(name + "." + (me + (rest - nTask)));
            int ngroups = nTask / nfwip;
            if (nTask % nfwip != 0) {
                ngroups++;
            }
            int groupMaster = (me / ngroups) * ngroups;
            for (int gr = 0; gr < ngroups; gr++) {
                if (me == groupMaster + gr) {
                    rd.readFile(file, me, me);
                }
                c.barrier();
            }
            rest -= nTask;
        }
        if (rest > 0) {
            DistributeFile.Layout l = DistributeFile.of(me, nTask, rest);
            Path file = Path.of(numFiles > 1 ? name + "." + l.fileNr() : name);
            int ngroups = rest / nfwip;
            if (rest % nfwip != 0) {
                ngroups++;
            }
            for (int gr = 0; gr < ngroups; gr++) {
                if (l.fileNr() / nfwip == gr) {
                    rd.readFile(file, l.masterTask(), l.lastTask());
                }
                c.barrier();
            }
        }
        if (rd.failure == null && rd.numPart > rd.maxPart) {
            // read_ic.c checks while it reads (endrun(1313), which aborts); the shares are sized by the
            // file, not by MaxPart, so the check can wait until here, where it is collective
            rd.failure = new GadgetFormatException("too many particles: " + rd.numPart + " exceed MaxPart "
                    + rd.maxPart + " on task " + me);
        }
        if (rd.failure == null && rd.numGas > rd.maxPartSph) {
            rd.failure = new GadgetFormatException("too many gas particles: " + rd.numGas + " exceed MaxPartSph "
                    + rd.maxPartSph + " on task " + me);
        }
        raiseOnEveryRank(c, rd.failure);

        Particles p = Particles.allocate(rd.maxPart, rd.maxPartSph);
        int nGas = rd.numGas;
        int n = 0;
        for (Particles src : rd.blocks) { // gas: in reading order
            copy(src, 0, src.gasCount(), p, n);
            n += src.gasCount();
        }
        for (int b = rd.blocks.size() - 1; b >= 0; b--) { // other types: the file read last is in front
            Particles src = rd.blocks.get(b);
            copy(src, src.gasCount(), src.count() - src.gasCount(), p, n);
            n += src.count() - src.gasCount();
        }
        p.setCounts(n, nGas);
        double[] massTable = rd.massTable != null ? rd.massTable : header.mass.clone();
        // read_ic.c: "makes sure that masses are initialized in the case that the mass-block is completely empty"
        for (int i = 0; i < n; i++) {
            if (massTable[p.type()[i]] != 0) {
                p.mass()[i] = massTable[p.type()[i]];
            }
        }
        applyGasTemperature(p, params, fromSnapshot);
        c.barrier();
        return new LoadedIcs(header, p, massTable, tot, totGas, fromSnapshot);
    }

    /**
     * read_ic.c:116-146: with {@code InitGasTemp > 0} the gas whose U is 0 gets the U of that temperature
     * (neutral gas up to 1e4 K, fully ionised above), then every gas U is raised to {@code MinEgySpec}.
     * From a snapshot ({@code RestartFlag == 2}) {@code InitGasTemp} is not used and only the minimum applies.
     * Local to the rank; the entropic function is computed later, in init.
     */
    private static void applyGasTemperature(Particles p, Parameters params, boolean fromSnapshot) {
        int nGas = p.gasCount();
        if (nGas == 0) {
            return;
        }
        Units units = Units.from(params);
        double[] u = p.entropy();
        double temp = params.getDouble(Param.InitGasTemp);
        if (!fromSnapshot && temp > 0) {
            double uInit = (BOLTZMANN / PROTONMASS) * temp;
            uInit *= units.unitMassInG() / units.unitEnergyInCgs();
            uInit *= 1.0 / GAMMA_MINUS1;
            double molecularWeight = temp > 1.0e4
                    ? 4 / (8 - 5 * (1 - HYDROGEN_MASSFRAC)) // full ionization
                    : 4 / (1 + 3 * HYDROGEN_MASSFRAC); // neutral gas
            uInit /= molecularWeight;
            for (int i = 0; i < nGas; i++) {
                if (u[i] == 0) {
                    u[i] = uInit;
                }
            }
        }
        double floor = units.minEgySpec();
        for (int i = 0; i < nGas; i++) {
            u[i] = Math.max(floor, u[i]);
        }
    }

    /**
     * Collective: if {@code failure} is not {@code null} on some rank, throws on every rank. The lowest failing
     * rank rethrows its own exception and broadcasts its text, which the others throw as an {@link IOException}.
     */
    private static void raiseOnEveryRank(Communicator c, IOException failure) throws IOException {
        int nTask = c.size();
        int[] lowest = new int[1];
        c.allreduce(new int[] {failure != null ? c.rank() : nTask}, lowest, 1, ReduceOp.MIN);
        int root = lowest[0];
        if (root == nTask) {
            return;
        }
        byte[] text = c.rank() == root ? failure.toString().getBytes(StandardCharsets.UTF_8) : null;
        int[] length = {text != null ? text.length : 0};
        c.bcast(length, 0, 1, root);
        if (text == null) {
            text = new byte[length[0]];
        }
        c.bcast(text, 0, length[0], root);
        if (c.rank() == root) {
            throw failure;
        }
        throw new IOException("reading the initial conditions failed on task " + root + ": "
                + new String(text, StandardCharsets.UTF_8));
    }

    /** Result of find_files on rank 0. */
    private record Found(int numFiles, GadgetHeader header) {
    }

    /** {@code name.0} when it exists and says {@code numFiles>1}, otherwise the single file {@code name}. */
    private static Found find(String name, int format) throws IOException {
        Path first = Path.of(name + ".0");
        if (Files.exists(first)) {
            GadgetHeader h = SnapshotFile.open(first, format).header();
            if (h.numFiles > 1) {
                return new Found(h.numFiles, h);
            }
        }
        Path single = Path.of(name);
        if (!Files.exists(single)) {
            throw new IOException("can't find initial conditions file: neither as '" + name + ".0' nor as '"
                    + name + "'");
        }
        return new Found(1, SnapshotFile.open(single, format).header());
    }

    /** The state of one rank while it takes part in read_file calls. */
    private static final class Reader {
        final Communicator c;
        final int format;
        final int chunk;
        final boolean fromSnapshot;
        final int maxPart;
        final int maxPartSph;
        /** This rank's share of every file it took part in, in reading order. */
        final List<Particles> blocks = new ArrayList<>();
        /** All.MassTable: the table of the first file this rank read. */
        double[] massTable;
        int numPart;
        int numGas;
        /** The first failure of this rank as a reader; it then reads nothing more, but keeps its group informed. */
        IOException failure;

        Reader(Communicator c, int format, int chunk, boolean fromSnapshot, int maxPart, int maxPartSph) {
            this.c = c;
            this.format = format;
            this.chunk = chunk;
            this.fromSnapshot = fromSnapshot;
            this.maxPart = maxPart;
            this.maxPartSph = maxPartSph;
        }

        /**
         * read_file(fname, readTask, lastTask): collective over {@code [master..last]}. A master that cannot
         * read the file (or failed before) records the failure and sends a failed header status, and the whole
         * group skips the file (see {@link #raiseOnEveryRank}).
         */
        void readFile(Path file, int master, int last) {
            int me = c.rank();
            Particles all = null;
            GadgetHeader h = null;
            byte[] hb = new byte[HEADER_BYTES];
            if (me == master) {
                if (failure == null) {
                    try {
                        SnapshotFile f = SnapshotFile.open(file, format);
                        h = f.header();
                        all = readAll(f, fromSnapshot);
                        encode(h, hb, 4);
                    } catch (IOException e) {
                        failure = e;
                    }
                }
                if (failure != null) {
                    putInt(hb, 0, 1);
                }
                for (int task = master + 1; task <= last; task++) {
                    c.ssend(hb, 0, HEADER_BYTES, task, TAG_HEADER);
                }
                if (failure != null) {
                    return;
                }
            } else {
                expect(c.recv(hb, 0, HEADER_BYTES, master, TAG_HEADER), HEADER_BYTES, file);
                if (getInt(hb, 0) != 0) {
                    return; // the master failed: it reports the failure
                }
                h = decode(hb, 4);
            }
            if (massTable == null) {
                massTable = h.mass.clone();
            }

            int ntask = last - master + 1;
            int nall = 0;
            int largest = 0;
            for (int t = 0; t < 6; t++) {
                nall += share(h.npart[t], ntask, me - master);
                largest = Math.max(largest, share(h.npart[t], ntask, 0));
            }
            int ngasLocal = share(h.npart[0], ntask, me - master);
            Particles local = Particles.allocate(nall, ngasLocal);
            // a gas chunk carries, after its records, the U of each particle as a double and, from a snapshot,
            // then every density and then every smoothing length
            int gasRecord = RECORD + gasBytes(fromSnapshot);
            byte[] buf = new byte[Math.min(chunk, Math.max(1, largest)) * gasRecord];
            int offset = 0;
            int src = 0; // next particle of the file (master only)
            for (int t = 0; t < 6; t++) {
                int n = h.npart[t];
                for (int task = master; task <= last && n > 0; task++) {
                    // C's do-while also sends an empty chunk to tasks with no particle of this type;
                    // here neither side does, which is equivalent
                    for (int left = share(n, ntask, task - master); left > 0;) {
                        int pc = Math.min(left, chunk);
                        int bytes = pc * (t == 0 ? gasRecord : RECORD);
                        if (me == master) {
                            for (int k = 0; k < pc; k++) {
                                ParticleCodec.pack(all, src + k, buf, k * RECORD);
                            }
                            if (t == 0) {
                                putColumn(all.entropy(), src, pc, buf, 0);
                                if (fromSnapshot) {
                                    putColumn(all.density(), src, pc, buf, 1);
                                    putColumn(all.hsml(), src, pc, buf, 2);
                                }
                            }
                            src += pc;
                            if (task != master) {
                                c.ssend(buf, 0, bytes, task, TAG_PDATA);
                            }
                        } else if (task == me) {
                            expect(c.recv(buf, 0, bytes, master, TAG_PDATA), bytes, file);
                        }
                        if (task == me) {
                            for (int k = 0; k < pc; k++) {
                                ParticleCodec.unpack(local, offset + k, buf, k * RECORD);
                            }
                            if (t == 0) {
                                getColumn(buf, 0, local.entropy(), offset, pc);
                                if (fromSnapshot) {
                                    getColumn(buf, 1, local.density(), offset, pc);
                                    getColumn(buf, 2, local.hsml(), offset, pc);
                                }
                            }
                            offset += pc;
                        }
                        left -= pc;
                    }
                }
            }
            local.setCounts(nall, ngasLocal);
            blocks.add(local);
            numPart += nall;
            numGas += ngasLocal;
        }
    }

    /** Writes {@code pc} values from {@code from} as gas column {@code col} of a chunk of {@code pc} records. */
    private static void putColumn(double[] values, int from, int pc, byte[] buf, int col) {
        int at = pc * (RECORD + col * Double.BYTES);
        for (int k = 0; k < pc; k++) {
            ByteView.putDouble(buf, at + k * Double.BYTES, values[from + k]);
        }
    }

    /** Reads what {@link #putColumn} wrote into {@code values} from index {@code to}. */
    private static void getColumn(byte[] buf, int col, double[] values, int to, int pc) {
        int at = pc * (RECORD + col * Double.BYTES);
        for (int k = 0; k < pc; k++) {
            values[to + k] = ByteView.getDouble(buf, at + k * Double.BYTES);
        }
    }

    /** {@code n_for_this_task}: n/ntask, plus one for the first n%ntask tasks of the group. */
    private static int share(int n, int ntask, int k) {
        return n / ntask + (k < n % ntask ? 1 : 0);
    }

    /** The whole file in type order (so gas first); types without a MASS entry get the file's header mass. */
    private static Particles readAll(SnapshotFile f, boolean fromSnapshot) throws IOException {
        GadgetHeader h = f.header();
        int n = 0;
        int[] start = new int[6];
        for (int t = 0; t < 6; t++) {
            start[t] = n;
            n += h.npart[t];
        }
        Particles all = Particles.allocate(n, h.npart[0]);
        fill(f, all, start, fromSnapshot);
        all.setCounts(n, h.npart[0]);
        for (int i = 0; i < n; i++) {
            int t = all.type()[i];
            if (!Block.MASS.carries(h, t)) {
                all.mass()[i] = h.mass[t];
            }
        }
        return all;
    }

    /**
     * Copies {@code n} particles of {@code src} from index {@code from} to {@code dst} from index {@code at}
     * (the fields {@link #fill} sets: for gas particles, which are the first of {@code src}, also U, density and
     * smoothing length, the last two 0 in initial conditions).
     */
    private static void copy(Particles src, int from, int n, Particles dst, int at) {
        System.arraycopy(src.pos(), 3 * from, dst.pos(), 3 * at, 3 * n);
        System.arraycopy(src.vel(), 3 * from, dst.vel(), 3 * at, 3 * n);
        System.arraycopy(src.mass(), from, dst.mass(), at, n);
        System.arraycopy(src.id(), from, dst.id(), at, n);
        System.arraycopy(src.type(), from, dst.type(), at, n);
        if (from < src.gasCount()) {
            System.arraycopy(src.entropy(), from, dst.entropy(), at, n);
            System.arraycopy(src.density(), from, dst.density(), at, n);
            System.arraycopy(src.hsml(), from, dst.hsml(), at, n);
        }
    }

    /** A message of the wrong length breaks the protocol on this rank alone: the world must be aborted. */
    private static void expect(int got, int want, Path file) {
        if (got != want) {
            throw new CommException(file + ": received " + got + " bytes, expected " + want);
        }
    }

    private static void encode(GadgetHeader h, byte[] b, int off) {
        h.write(ByteBuffer.wrap(b, off, GadgetHeader.SIZE).order(ByteOrder.LITTLE_ENDIAN));
    }

    private static GadgetHeader decode(byte[] b, int off) {
        return GadgetHeader.read(ByteBuffer.wrap(b, off, GadgetHeader.SIZE).order(ByteOrder.LITTLE_ENDIAN));
    }

    private static void putInt(byte[] b, int off, int v) {
        ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).putInt(off, v);
    }

    private static int getInt(byte[] b, int off) {
        return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).getInt(off);
    }

    private static LoadedIcs loadSerial(Parameters params, boolean fromSnapshot) throws IOException {
        String name = params.getString(Param.InitCondFile);
        int format = params.getInt(Param.ICFormat);
        if (format != 1 && format != 2) {
            throw new GadgetFormatException("ICFormat " + format + " is not supported (only 1 and 2)");
        }
        List<SnapshotFile> files = openAll(name, format);
        GadgetHeader header = files.get(0).header();
        if (header.numFiles <= 1) {
            for (int t = 0; t < 6; t++) {
                header.npartTotal[t] = header.npart[t];
            }
        }
        long totGas = header.npartTotal[0];
        long tot = 0;
        for (long n : header.npartTotal) {
            tot += n;
        }
        double[] massTable = header.mass.clone();

        double factor = params.getDouble(Param.PartAllocFactor);
        int maxPart = Particles.maxPart(factor, tot, 1);
        int maxPartSph = Particles.maxPart(factor, totGas, 1);
        Particles p = Particles.allocate(maxPart, maxPartSph);

        long nGas = 0;
        long nOther = 0;
        for (SnapshotFile f : files) {
            int[] np = f.header().npart;
            nGas += np[0];
            nOther += np[1] + np[2] + np[3] + np[4] + np[5];
        }
        if (nGas + nOther > maxPart || nGas > maxPartSph) {
            throw new GadgetFormatException("too many particles: " + (nGas + nOther) + " (gas " + nGas
                    + ") exceed capacity " + maxPart + " (gas " + maxPartSph + ")");
        }
        // Gas first over all files, then types 1..5 in file order (read_ic.c opens a gap per file).
        int gasAt = 0;
        int otherAt = (int) nGas;
        for (SnapshotFile f : files) {
            int[] start = new int[6];
            for (int t = 0; t < 6; t++) {
                if (t == 0) {
                    start[0] = gasAt;
                    gasAt += f.header().npart[0];
                } else {
                    start[t] = otherAt;
                    otherAt += f.header().npart[t];
                }
            }
            fill(f, p, start, fromSnapshot);
        }
        p.setCounts((int) (nGas + nOther), (int) nGas);

        // masses of types with a header mass (read_ic.c: "makes sure that masses are initialized")
        for (int i = 0; i < p.count(); i++) {
            if (massTable[p.type()[i]] != 0) {
                p.mass()[i] = massTable[p.type()[i]];
            }
        }
        applyGasTemperature(p, params, fromSnapshot);
        return new LoadedIcs(header, p, massTable, tot, totGas, fromSnapshot);
    }

    /** One file, or {@code name.0 .. name.(n-1)} when {@code name.0} exists and says n>1 (find_files). */
    private static List<SnapshotFile> openAll(String name, int format) throws IOException {
        List<SnapshotFile> files = new ArrayList<>();
        Path first = Path.of(name + ".0");
        if (Files.exists(first)) {
            SnapshotFile f0 = SnapshotFile.open(first, format);
            int n = f0.header().numFiles;
            if (n > 1) {
                files.add(f0);
                for (int i = 1; i < n; i++) {
                    files.add(SnapshotFile.open(Path.of(name + "." + i), format));
                }
                return files;
            }
        }
        Path single = Path.of(name);
        if (!Files.exists(single)) {
            throw new IOException("can't find initial conditions file: neither as '" + name + ".0' nor as '"
                    + name + "'");
        }
        files.add(SnapshotFile.open(single, format));
        return files;
    }

    /**
     * Reads the blocks of one file into {@code p}; {@code start[t]} is the first index of type t. RHO and HSML are
     * read only with {@code fromSnapshot}, and are then required if the file has gas.
     */
    private static void fill(SnapshotFile f, Particles p, int[] start, boolean fromSnapshot) throws IOException {
        GadgetHeader h = f.header();
        float[] pos = f.readFloats(Block.POS);
        float[] vel = f.readFloats(Block.VEL);
        int[] ids = f.readIds();
        float[] mass = f.has(Block.MASS) ? f.readFloats(Block.MASS) : null;
        float[] u = f.has(Block.U) ? f.readFloats(Block.U) : null;
        // RHO and HSML of an IC are ignored (read_ic.c: RestartFlag == 0 && blocknr > IO_U)
        boolean gasState = fromSnapshot && h.npart[0] > 0;
        float[] rho = gasState ? f.readFloats(Block.RHO) : null;
        float[] hsml = gasState ? f.readFloats(Block.HSML) : null;
        int inFile = 0;
        int inMass = 0;
        for (int t = 0; t < 6; t++) {
            for (int k = 0; k < h.npart[t]; k++, inFile++) {
                int i = start[t] + k;
                for (int c = 0; c < 3; c++) {
                    p.pos()[3 * i + c] = pos[3 * inFile + c];
                    p.vel()[3 * i + c] = vel[3 * inFile + c];
                }
                p.id()[i] = ids[inFile];
                p.type()[i] = (byte) t;
                if (mass != null && Block.MASS.carries(h, t)) {
                    p.mass()[i] = mass[inMass++];
                }
                if (t == 0) {
                    if (u != null) {
                        p.entropy()[i] = u[k];
                    }
                    if (gasState) {
                        p.density()[i] = rho[k];
                        p.hsml()[i] = hsml[k];
                    }
                }
            }
        }
    }
}
