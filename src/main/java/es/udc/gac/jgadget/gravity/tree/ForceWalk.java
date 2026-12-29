// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.tree;

/**
 * A gravitational tree walk for one target particle, as used by the distributed gravity pass:
 * the pure-tree {@link TreeWalk} ({@code force_treeevaluate}) or the short-range walk of TreePM
 * {@link TreeWalkShortRange} ({@code force_treeevaluate_shortrange}). Both return the
 * acceleration without the factor {@code G} and the number of interactions.
 */
public interface ForceWalk {

    /**
     * Mode 0: the G-free acceleration on local particle {@code target} from this rank's tree,
     * written to {@code accOut[0..2]}. Reaching a pseudo particle sets {@code exportFlag[task]}
     * for the rank owning that top leaf (flags are only set, never cleared).
     *
     * @param exportFlag one flag per rank, or {@code null} if the tree must not contain
     *     reachable pseudo particles
     * @return the number of interactions
     */
    double evaluateLocal(int target, double[] accOut, boolean useBarnesHut, boolean[] exportFlag);

    /**
     * Mode 1: the G-free acceleration that this rank's particles exert on a particle imported
     * from another rank, written to {@code accOut[0..2]}.
     *
     * @param type particle type of the target (selects its softening)
     * @param oldAcc the target's {@code OldAcc}, for the relative criterion
     * @return the number of interactions
     */
    double evaluateImported(double x, double y, double z, int type, double oldAcc, double[] accOut,
            boolean useBarnesHut);
}
