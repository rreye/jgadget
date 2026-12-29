// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (begrun.c, restart.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.restart;

import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.Parameters;
import java.util.Collections;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/** The parameters of a resumed run: those saved in the restart file, except the ones that C lets the user change. */
public final class ResumeParameters {

    /**
     * The parameters taken from the new parameter file. The first group is what {@code begrun()} copies back into
     * {@code All} after {@code restart()} (begrun.c:75-121); its {@code BunchSize*} derive from {@code BufferSize}, and
     * its output times are read again from {@code OutputListFilename}.
     */
    static final Set<Param> TAKEN_FROM_FILE = Collections.unmodifiableSet(EnumSet.of(
            Param.MinSizeTimestep, Param.MaxSizeTimestep, Param.BufferSize,
            Param.TimeLimitCPU, Param.ResubmitOn, Param.TimeBetSnapshot, Param.TimeBetStatistics,
            Param.CpuTimeBetRestartFile, Param.ErrTolIntAccuracy, Param.MaxRMSDisplacementFac,
            Param.ErrTolForceAcc,
            Param.TypeOfTimestepCriterion, Param.TypeOfOpeningCriterion, Param.NumFilesWrittenInParallel,
            Param.TreeDomainUpdateFrequency,
            Param.SnapFormat, Param.NumFilesPerSnapshot, Param.MaxNumNgbDeviation, Param.ArtBulkViscConst,
            Param.OutputListOn, Param.CourantFac,
            Param.ResubmitCommand, Param.OutputListFilename, Param.OutputDir, Param.RestartFile, Param.EnergyFile,
            Param.InfoFile, Param.CpuFile, Param.TimingsFile, Param.SnapshotFileBase,
            // restart(), which reads the particles and the tree with the new capacities
            Param.PartAllocFactor, Param.TreeAllocFactor,
            // readjust_timebase()
            Param.TimeMax));

    private ResumeParameters() {
    }

    /**
     * The parameters of the resumed run. Local. A {@code TimeMax} that differs still needs the integer times of the
     * saved state to be readjusted, and a smaller one is rejected there, not here.
     *
     * @param saved    the parameters in the restart file
     * @param given    those of the parameter file of this run
     * @param warnings receives a message for each parameter whose given value is ignored and differs from the saved
     *     one (C ignores it silently); numbers are compared by value
     */
    public static Parameters merge(Parameters saved, Parameters given, List<String> warnings) {
        Parameters merged = saved;
        for (Param p : Param.values()) {
            if (TAKEN_FROM_FILE.contains(p)) {
                merged = merged.withOverride(p, given.typed(p));
            } else if (!sameValue(saved, given, p)) {
                warnings.add(p + " = " + given.typed(p) + " in the parameter file is ignored: it can't be changed on a"
                        + " restart, and the restart file has " + saved.typed(p));
            }
        }
        return merged;
    }

    private static boolean sameValue(Parameters a, Parameters b, Param p) {
        return switch (p.type()) {
            case REAL -> a.getDouble(p) == b.getDouble(p);
            case INT -> a.getInt(p) == b.getInt(p);
            case STRING -> a.getString(p).equals(b.getString(p));
        };
    }
}
