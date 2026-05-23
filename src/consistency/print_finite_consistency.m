function print_finite_consistency(cons)
    fprintf('  E[V^2] from selected VIX targets      = %.8f\n', cons.EV2_vix);
    fprintf('  E[L(S2)] from selected SPX T2 targets = %.8f\n', cons.EL_S2);
    fprintf('  E[L(F12*S1)] from selected SPX T1     = %.8f\n', cons.EL_F12S1);
    fprintf('  Eq (39) LHS  E2[L(S2)] - E1[L(F12*S1)] = %.8f\n', cons.EL_gap_spx);
    fprintf('  Eq (39) RHS  E^V[V^2]                   = %.8f\n', cons.EV2_vix);
    fprintf('  Eq (39) residual (RHS - LHS)            = %.8e\n', cons.gap_vix_minus_spx);
    fprintf('  Eq (39) relative error (LHS-RHS)/RHS    = %.6f%%\n', cons.rel_error * 100);
end
