function audit = audit_guyon_target_residuals(prior, theta0, targets)
%AUDIT_GUYON_TARGET_RESIDUALS Residuals of the normalized starting measure.
% This isolates discretization/support error before the Sinkhorn multipliers
% move. If these residuals are already large, the issue is not a plotting
% artifact; it is the finite prior grid or the chosen calibration targets.

    theta = theta0;
    phi0 = guyon_phi_functions(prior, theta);
    mass0 = sum(phi0.weighted_mass(:));

    theta.c = theta.c - log(mass0);
    phi = guyon_phi_functions(prior, theta);
    mass = sum(phi.weighted_mass(:));

    audit = struct();
    audit.normalizing_c_shift = -log(mass0);
    audit.mass_before_normalization = mass0;
    audit.mass_after_normalization = mass;
    audit.mass_residual = mass - 1;
    audit.F1_residual = phi.Phi_dS0 - targets.F1;
    audit.FV_residual = phi.Phi_dV0 - targets.FV;
    audit.C1_residual = phi.Phi1_vals - targets.C1(:);
    audit.CV_residual = phi.PhiV_vals - targets.CV(:);
    audit.C2_residual = phi.Phi2_vals - targets.C2(:);
    audit.DS_residual = phi.PhiDeltaS;
    audit.DL_residual = phi.PhiDeltaL;

    audit.abs_F1 = abs_scalar(audit.F1_residual);
    audit.abs_FV = abs_scalar(audit.FV_residual);
    audit.max_abs_C1 = max_abs(audit.C1_residual);
    audit.max_abs_CV = max_abs(audit.CV_residual);
    audit.max_abs_C2 = max_abs(audit.C2_residual);
    audit.max_abs_DS = max_abs(audit.DS_residual);
    audit.max_abs_DL = max_abs(audit.DL_residual);
end

function val = abs_scalar(x)
    if isempty(x)
        val = 0;
    else
        val = abs(x(1));
    end
end

function val = max_abs(x)
    if isempty(x)
        val = 0;
        return;
    end

    x = x(:);
    x = x(isfinite(x));
    if isempty(x)
        val = NaN;
    else
        val = max(abs(x));
    end
end
