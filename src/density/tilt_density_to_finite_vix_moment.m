function [q_tilt, info] = tilt_density_to_finite_vix_moment(xgrid_pts, q_base, K_dec, mean_target, finite_second_target)
% Tilt q_base so the selected finite VIX call targets imply the same
% second moment used by the finite SPX consistency check.
    xgrid_pts = xgrid_pts(:);
    q_base = q_base(:);
    K_dec = K_dec(:);

    finite_err = @(lam) local_finite_vix_error(lam, xgrid_pts, q_base, K_dec, mean_target, finite_second_target);

    lam = [0; 0];
    success = false;
    if exist('fsolve', 'file') == 2
        try
            fsopts = optimoptions('fsolve', 'Display', 'off', ...
                'FunctionTolerance', 1e-12, 'StepTolerance', 1e-12, 'MaxIterations', 400);
            [lam, fval, exitflag] = fsolve(finite_err, lam, fsopts);
            success = exitflag > 0 && max(abs(fval)) < 1e-8;
        catch
            success = false;
        end
    end

    if ~success
        obj = @(z) sum(finite_err(z).^2);
        fmopts = optimset('Display', 'off', 'TolX', 1e-12, 'TolFun', 1e-12, ...
            'MaxIter', 1000, 'MaxFunEvals', 4000);
        lam = fminsearch(obj, lam, fmopts);
        fval = finite_err(lam);
        success = max(abs(fval)) < 1e-8;
    end

    q_tilt = local_apply_tilt(lam, xgrid_pts, q_base);
    info = struct('success', success, 'lambda', lam(:), 'residual', finite_err(lam));
end
