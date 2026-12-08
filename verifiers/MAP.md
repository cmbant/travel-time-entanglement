# Verification scripts and where the documents cite them

Each verifier script of the repository with its captured output (`logs/<script>.txt`) and the labels of the paper and
of the companion document that name it. Labels are those of the TeX sources in `paper/` and `notes/`; numbers are
those of the compiled PDFs. `explore_*` scripts give numerical evidence only and back no proof. Helper modules are
imported by the scripts. The figure scripts regenerate `paper/figures/` when run from `verifiers/` (they overwrite it).

| script | log | cited in (label, number) |
|---|---|---|
| `explore_w1_cb_phase_law.py` | `logs/explore_w1_cb_phase_law.txt` | paper: `rem:centrallaw` (F.12) |
| `explore_w1_double_well.py` | `logs/explore_w1_double_well.txt` | paper: `prop:res-twolevel` (C.31), `sec:traps` (C 6), `thm:res-doublet` (C.30) |
| `explore_w1_kernel_moments.py` | `logs/explore_w1_kernel_moments.txt` | companion: `rem:mo-num` (3.57) |
| `explore_w1_mk_parity.py` | `logs/explore_w1_mk_parity.txt` | companion: `rem:ip-K3` (3.79) |
| `explore_w1_orbit_cuts.py` | `logs/explore_w1_orbit_cuts.txt` | companion: `rem:oc-scope` (3.66); paper: `thm:oc-decouple` (C.25) |
| `explore_w1_ring_corner_sum_rule.py` | `logs/explore_w1_ring_corner_sum_rule.txt` | companion: `rem:ringsumnum` (3.32) |
| `explore_w1_si_trap_parity.py` | `logs/explore_w1_si_trap_parity.txt` | companion: `rem:si-trap-parity` (3.129) |
| `explore_w1_thermal.py` | `logs/explore_w1_thermal.txt` | paper: `sec:discussion` (VI) |
| `explore_w1_turning_layer.py` | `logs/explore_w1_turning_layer.txt` | companion: `rem:fkt2-num` (6.13) |
| `verify_bulk_heun_q2.py` | `logs/verify_bulk_heun_q2.txt` | paper: (text only) |
| `verify_finite_racah.py` | – | paper: (text only) |
| `verify_hyperbolic_norming_rigidity.py` | `logs/verify_hyperbolic_norming_rigidity.txt` | paper: (text only) |
| `verify_w1_arc_identity.py` | `logs/verify_w1_arc_identity.txt` | paper: `lem:arcidentity` (G.5) |
| `verify_w1_barnes_gamma_identity.py` | `logs/verify_w1_barnes_gamma_identity.txt` | paper: `eq:BGpsi` (B.37), `eq:entropyBarnes` (B.41), `eq:sechFT` (B.61), `res:constants` (5), `thm:BG` (B.17) |
| `verify_w1_calib_twoscale.py` | `logs/verify_w1_calib_twoscale.txt` | paper: `lem:ttkc` (C.10), `prop:calcore` (B.3), `thm:ttcal` (C.11) |
| `verify_w1_calibration.py` | `logs/verify_w1_calibration.txt` | companion: `cor:exponents` (1.69), `eq:calUps` (1.29), `eq:calid` (1.30), `lem:c1map` (1.36), `lem:calphase` (1.34), `lem:strip` (1.67), `rem:k4` (1.63), `thm:calone` (1.30), `thm:higherfar` (1.62) |
| `verify_w1_calibration_turning.py` | `logs/verify_w1_calibration_turning.txt` | companion: `sec:tcnum` (6E), `thm:sharpturn` (6.32) |
| `verify_w1_cb_commutator_sharp.py` | `logs/verify_w1_cb_commutator_sharp.txt` | paper: `lem:fsdiv` (C.7), `lem:schur` (C.6), `prop:ttcomm` (C.8), `res:tt` (3) |
| `verify_w1_cb_offset.py` | `logs/verify_w1_cb_offset.txt` | paper: `cor:ttvar` (C.17), `res:lattice` (4), `thm:ttoffset` (C.16) |
| `verify_w1_cb_polywindow.py` | `logs/verify_w1_cb_polywindow.txt` | paper: `lem:polycorner` (B.2), `prop:ttfar` (C.12), `res:tt` (3), `thm:cbglobal` (C.13), `thm:ttcal` (C.11), `thm:ttphase` (C.4) |
| `verify_w1_cb_rigidity.py` | `logs/verify_w1_cb_rigidity.txt` | paper: `prop:rigid` (C.53) |
| `verify_w1_cb_trap_doublet.py` | `logs/verify_w1_cb_trap_doublet.txt` | paper: `prop:cbtrap` (F.10), `res:nonlocal` (2) |
| `verify_w1_cb_travel_time.py` | `logs/verify_w1_cb_travel_time.txt` | paper: `lem:kd` (C.9), `lem:ttdecouple` (C.3), `lem:ttkc` (C.10), `lem:ttwkb` (C.5), `prop:ttcomm` (C.8), `res:lattice` (4), `res:tt` (3), `sec:cbglobal` (C) |
| `verify_w1_cb_weakclass.py` | `logs/verify_w1_cb_weakclass.txt` | paper: `def:globalclass` (C.1), `prop:ttcomm` (C.8), `prop:ttfar` (C.12), `thm:cbglobal` (C.13) |
| `verify_w1_cc_S1.py` | `logs/verify_w1_cc_S1.txt` | companion: `eq:S1-wr` (7.44), `rem:cc-S` (7.117) |
| `verify_w1_cc_W.py` | `logs/verify_w1_cc_W.txt` | companion: `rem:cc-W` (7.118) |
| `verify_w1_cc_cal.py` | `logs/verify_w1_cc_cal.txt` | companion: `sec:ct` (7M) |
| `verify_w1_cc_corner.py` | `logs/verify_w1_cc_corner.txt` | companion: `rem:cc-corner` (7.112) |
| `verify_w1_cc_local.py` | `logs/verify_w1_cc_local.txt` | companion: (text only) |
| `verify_w1_cg_mutual_information.py` | `logs/verify_w1_cg_mutual_information.txt` | paper: `cor:cg-mi` (C.67) |
| `verify_w1_chord_kernel.py` | `logs/verify_w1_chord_kernel.txt` | companion: `rem:cv-num` (3.40), `rem:mo-num` (3.57) |
| `verify_w1_chord_variance.py` | `logs/verify_w1_chord_variance.txt` | companion: `rem:cv-num` (3.40) |
| `verify_w1_compact_strengthening.py` | `logs/verify_w1_compact_strengthening.txt` | paper: (text only) |
| `verify_w1_corner_comparison.py` | `logs/verify_w1_corner_comparison.txt` | companion: `cor:exponents` (1.69), `eq:calUps` (1.29), `eq:calid` (1.30), `lem:c1map` (1.36), `lem:calphase` (1.34), `lem:strip` (1.67), `rem:scnum` (1.29), `thm:calone` (1.30) |
| `verify_w1_corner_kernel.py` | `logs/verify_w1_corner_kernel.txt` | paper: `lem:ttkc` (C.10) |
| `verify_w1_counting_ldp.py` | `logs/verify_w1_counting_ldp.txt` | companion: `prop:ctent` (7.104) |
| `verify_w1_cov_rate.py` | `logs/verify_w1_cov_rate.txt` | paper: `prop:mkcov` (C.58), `thm:mkmaster` (C.35) |
| `verify_w1_ct_cut.py` | `logs/verify_w1_ct_cut.txt` | companion: `rem:cc-doublet` (7.119) |
| `verify_w1_ct_entropy.py` | `logs/verify_w1_ct_entropy.txt` | companion: `ct:conj` (7.89), `prop:ctlead` (7.103), `thm:cc-reduction` (7.115), `thm:tbe-ent` (7.27) |
| `verify_w1_edge_crossover.py` | `logs/verify_w1_edge_crossover.txt` | companion: `rem:ec-num` (2.67) |
| `verify_w1_edge_general.py` | `logs/verify_w1_edge_general.txt` | paper: `res:edge` (7), `thm:edge` (E.3) |
| `verify_w1_entanglement_towers.py` | `logs/verify_w1_entanglement_towers.txt` | paper: `cor:towers` (B.27) |
| `verify_w1_exact_heun_calibration.py` | `logs/verify_w1_exact_heun_calibration.txt` | paper: `prop:bisp` (E.2) |
| `verify_w1_far_weight.py` | `logs/verify_w1_far_weight.txt` | companion: `lem:normalorder` (1.59), `rem:k4` (1.63), `rem:meso-weight` (2.25), `thm:higherfar` (1.62), `thm:higherfar-turn` (1.64) |
| `verify_w1_far_weight_turning.py` | `logs/verify_w1_far_weight_turning.txt` | companion: `rem:junction` (1.65) |
| `verify_w1_fcs_pi.py` | `logs/verify_w1_fcs_pi.txt` | paper: `thm:fullcircle` (B.24) |
| `verify_w1_fractional_moments.py` | `logs/verify_w1_fractional_moments.txt` | paper: `prop:FMjacobi` (B.15) |
| `verify_w1_global_constants.py` | `logs/verify_w1_global_constants.txt` | paper: `cor:intoffset` (B.26), `eq:cn` (B.53), `eq:kintegral` (B.33), `lem:tttrace` (C.14), `prop:instances` (C.15), `rem:renyiosc` (B.23), `res:constants` (5), `thm:barnes` (B.18), `thm:entropy` (B.19), `thm:integral` (B.16), `thm:symres` (B.25), `thm:tracecore` (B.12) |
| `verify_w1_gluing.py` | `logs/verify_w1_gluing.txt` | paper: `res:cuts` (6), `sec:gluing` (C 8), `thm:cgh` (C.64) |
| `verify_w1_hahn.py` | `logs/verify_w1_hahn.txt` | paper: `prop:bisp` (E.2), `res:constants` (5) |
| `verify_w1_hermite_center.py` | `logs/verify_w1_hermite_center.txt` | paper: `lem:Hturn` (D.6) |
| `verify_w1_hermite_diagonal.py` | `logs/verify_w1_hermite_diagonal.txt` | paper: `lem:Hkernel` (D.4) |
| `verify_w1_hermite_trap.py` | `logs/verify_w1_hermite_trap.txt` | paper: `app:hermite` (D), `res:hermite` (8) |
| `verify_w1_heun_duality.py` | `logs/verify_w1_heun_duality.txt` | paper: (text only) |
| `verify_w1_interval_parity.py` | `logs/verify_w1_interval_parity.txt` | companion: `rem:ip-num` (3.80) |
| `verify_w1_kernel_turning.py` | `logs/verify_w1_kernel_turning.txt` | companion: `sec:kt-num` (6C) |
| `verify_w1_krawtchouk.py` | `logs/verify_w1_krawtchouk.txt` | paper: `def:globalclass` (C.1), `prop:bisp` (E.2) |
| `verify_w1_lens_weight_rates.py` | `logs/verify_w1_lens_weight_rates.txt` | paper: (text only) |
| `verify_w1_low_temperature.py` | `logs/verify_w1_low_temperature.txt` | paper: `prop:lowT` (C.18), `res:constants` (5), `res:cuts` (6) |
| `verify_w1_manuscript_figure.py` | `logs/verify_w1_manuscript_figure.txt` | companion: `fig:spectra` (1); paper: (text only) |
| `verify_w1_master_cuts.py` | `logs/verify_w1_master_cuts.txt` | paper: `lem:mkalg` (C.39), `lem:mkdecomp` (C.37), `lem:mkschur` (C.38), `res:cuts` (6), `sec:mk` (C 7), `thm:mkmaster` (C.35) |
| `verify_w1_meso_weight.py` | `logs/verify_w1_meso_weight.txt` | helper module |
| `verify_w1_meso_weight_tt.py` | `logs/verify_w1_meso_weight_tt.txt` | companion: `rem:meso-audit` (2.50), `rem:mesonum` (2.51) |
| `verify_w1_mesoentropy.py` | `logs/verify_w1_mesoentropy.txt` | companion: `rem:mesonum` (2.51) |
| `verify_w1_mesoscopic_cuts.py` | `logs/verify_w1_mesoscopic_cuts.txt` | companion: `rem:mesonum` (2.51) |
| `verify_w1_physics_fig0_picture.py` | `logs/verify_w1_physics_fig0_picture.txt` | paper: `fig:picture` (1), `res:tt` (3) |
| `verify_w1_physics_fig1_locality.py` | `logs/verify_w1_physics_fig1_locality.txt` | paper: `fig:locality` (2), `prop:res-twolevel` (C.31), `thm:res-doublet` (C.30) |
| `verify_w1_physics_fig2_traveltime.py` | `logs/verify_w1_physics_fig2_traveltime.txt` | paper: `fig:traveltime` (3), `prop:ttcomm` (C.8), `thm:cbglobal` (C.13), `thm:ttcal` (C.11) |
| `verify_w1_physics_fig3_spectral.py` | `logs/verify_w1_physics_fig3_spectral.txt` | paper: `cor:ttvar` (C.17), `fig:spectral` (4), `thm:ttoffset` (C.16), `thm:ttphase` (C.4) |
| `verify_w1_physics_fig4_trap.py` | `logs/verify_w1_physics_fig4_trap.txt` | paper: `fig:trap` (5) |
| `verify_w1_racah_farweight.py` | `logs/verify_w1_racah_farweight.txt` | paper: (text only) |
| `verify_w1_racah_traveltime.py` | `logs/verify_w1_racah_traveltime.txt` | paper: (text only) |
| `verify_w1_racah_unfold.py` | `logs/verify_w1_racah_unfold.txt` | paper: (text only) |
| `verify_w1_racah_window.py` | `logs/verify_w1_racah_window.txt` | paper: (text only) |
| `verify_w1_resonant_doublet.py` | `logs/verify_w1_resonant_doublet.txt` | paper: `prop:res-twolevel` (C.31), `rem:res-reading` (C.32), `res:nonlocal` (2), `thm:res-doublet` (C.30) |
| `verify_w1_ring.py` | `logs/verify_w1_ring.txt` | companion: `lem:ringlevels` (3.2), `prop:ringopen` (3.10), `prop:ringrigid` (3.12), `rem:ringbeta` (3.6) |
| `verify_w1_ring_chord_kernel.py` | `logs/verify_w1_ring_chord_kernel.txt` | companion: `rem:fkr-num` (1.24) |
| `verify_w1_ring_gluing.py` | `logs/verify_w1_ring_gluing.txt` | companion: `rem:cgr-num` (3.97), `rem:sr-ring` (3.104) |
| `verify_w1_ring_rates.py` | `logs/verify_w1_ring_rates.txt` | companion: `rem:sr-ring` (3.104) |
| `verify_w1_schmidt_trunc.py` | `logs/verify_w1_schmidt_trunc.txt` | companion: `sec:cl-schmidt` (1K) |
| `verify_w1_separation_rates.py` | `logs/verify_w1_separation_rates.txt` | paper: `cor:sr-renyi` (C.75), `lem:sr-duh` (C.71), `lem:sr-nuc` (C.69), `lem:sr-renyi-slit` (C.74), `lem:sr-tail` (C.70), `sec:sr` (C 9), `thm:sr-main` (C.72) |
| `verify_w1_sharp_phase.py` | `logs/verify_w1_sharp_phase.txt` | companion: `cor:exponents` (1.69), `lem:gammacut` (1.52), `lem:strip` (1.67), `rem:LFeff` (1.57), `rem:S2num` (1.58), `rem:k4` (1.63), `thm:calone` (1.30), `thm:cv` (3.33), `thm:higherfar` (1.62) |
| `verify_w1_sharp_phase_turning.py` | `logs/verify_w1_sharp_phase_turning.txt` | companion: (text only) |
| `verify_w1_single_copy.py` | `logs/verify_w1_single_copy.txt` | paper: `eq:singlecopy` (B.46), `prop:singlecopy` (B.22) |
| `verify_w1_slit_weights.py` | `logs/verify_w1_slit_weights.txt` | paper: `cor:sr-renyi` (C.75), `lem:sr-duh` (C.71), `lem:sr-nuc` (C.69), `lem:sr-renyi-slit` (C.74), `lem:sr-tail` (C.70), `thm:sr-main` (C.72) |
| `verify_w1_small_cloud.py` | `logs/verify_w1_small_cloud.txt` | paper: `eq:introlattice` (I.2), `fig:picture` (1), `res:constants` (5), `res:lattice` (4), `tab:smallcloud` (II) |
| `verify_w1_smooth_critical.py` | `logs/verify_w1_smooth_critical.txt` | paper: `eq:frozendensity` (F.1), `lem:loewner` (F.2), `lem:noturn` (F.6), `res:local` (1), `sec:critical` (F) |
| `verify_w1_trap_balls_airy_layer.py` | `logs/verify_w1_trap_balls_airy_layer.txt` | companion: (text only) |
| `verify_w1_trap_balls_cal.py` | `logs/verify_w1_trap_balls_cal.txt` | companion: `rem:tbe-calnum` (7.55) |
| `verify_w1_trap_balls_entropy_const.py` | `logs/verify_w1_trap_balls_entropy_const.txt` | companion: `rem:tbe-num` (7.43) |
| `verify_w1_trap_balls_hardend.py` | `logs/verify_w1_trap_balls_hardend.txt` | companion: `rem:tbe-calnum` (7.55) |
| `verify_w1_trap_balls_strip.py` | `logs/verify_w1_trap_balls_strip.txt` | companion: `rem:tbe-stripnum` (7.62) |
| `verify_w1_trap_balls_strip_cal.py` | `logs/verify_w1_trap_balls_strip_cal.txt` | companion: `rem:tbe-scnum` (7.76) |
| `verify_w1_trap_balls_strip_phase.py` | `logs/verify_w1_trap_balls_strip_phase.txt` | companion: `rem:tbe-spnum` (7.72) |
| `verify_w1_trap_balls_symres.py` | `logs/verify_w1_trap_balls_symres.txt` | companion: (text only) |
| `verify_w1_traps.py` | `logs/verify_w1_traps.txt` | paper: `lem:fsdiv` (C.7), `lem:trapprofile` (C.19), `res:tt` (3), `sec:traps` (C 6) |
| `verify_w1_ttwkb_local.py` | `logs/verify_w1_ttwkb_local.txt` | paper: `eq:ttwindow` (C.5), `lem:ttwkb` (C.5), `prop:ttcomm` (C.8) |
| `verify_w1_turning_ends.py` | `logs/verify_w1_turning_ends.txt` | companion: `rem:fkt-num` (6.7); paper: `res:cuts` (6), `sec:gluing` (C 8) |
| `verify_w1_turnmass_sharp.py` | `logs/verify_w1_turnmass_sharp.txt` | paper: `lem:turnmass` (C.22) |
| `verify_w1_variance_sum.py` | `logs/verify_w1_variance_sum.txt` | paper: (text only) |
| `w1_figcommon.py` | – | helper module |
