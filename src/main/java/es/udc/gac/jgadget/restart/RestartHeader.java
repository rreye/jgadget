// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.restart;

import es.udc.gac.jgadget.config.BuildOptions;

/**
 * What a restart file says about the run that wrote it, checked before anything else is read.
 *
 * @param version format version of the file, {@link #VERSION} for the files this code writes and accepts
 * @param nTask   number of ranks of the run ({@code NTask}); a restart needs the same number
 * @param options the build options of the run ({@link BuildOptions#canonical()})
 * @param step    {@code All.NumCurrentTiStep}, the number of completed steps; the same in the files of all the ranks
 */
public record RestartHeader(int version, int nTask, String options, long step) {

    /** The current format version. Increase it with every change of what the files hold. */
    public static final int VERSION = 1;

    /** The header of a file written now by a run of {@code nTask} ranks. */
    public static RestartHeader of(int nTask, BuildOptions options, long step) {
        return new RestartHeader(VERSION, nTask, options.canonical(), step);
    }
}
