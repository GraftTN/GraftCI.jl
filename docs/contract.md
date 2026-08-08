# GraftCI contract baseline

This repository implements the accepted `graft-ci` plan as a clean-room Julia
workspace.  The five package UUIDs and dependency direction are fixed in the
package manifests.  Version 1 uses the global impurity-then-bath fermion order,
the `(c†)^n|0>` convention, one-based public ranks, and explicit
`EnergyConvention(included_mu)`.  Only finite, normal, number-conserving
fermionic problems are execution eligible; additive actions and anonymous
local routing remain fail-closed extension seams.

Mathematical provenance is public: Kolorenč–Shick–Lichtenstein, PRB 92 085125
(2015), DOI 10.1103/PhysRevB.92.085125; Wallerberger–Held, PRR 4 033238
(2022), DOI 10.1103/PhysRevResearch.4.033238; and Davidson, JCP 17 87
(1975), DOI 10.1016/0021-9991(75)90065-0.  No reference implementation or
private behavioural-oracle source is tracked here.
