function [q_tilt, info] = tilt_density_to_moments(xgrid_pts, q_base, mean_target, second_target)
% Tilt q_base (PDF in 1/VIX-pts, xgrid_pts in VIX-pts) so that
% E[V] = mean_target and E[V^2] = second_target (both in decimal VIX).
    xgrid_pts = xgrid_pts(:);
    q_base = q_base(:);

    second_min = (min(xgrid_pts) / 100)^2;
    second_max = (max(xgrid_pts) / 100)^2;
    if second_target <= second_min || second_target >= second_max
        q_tilt = q_base;
        info = struct('success', false, 'reason', 'second_moment_out_of_support');
        return;
    end

    moment_err = @(lam) local_moment_error(lam, xgrid_pts, q_base, mean_target, second_target);

    lam = [0; 0];
    success = false;
    if exist('fsolve', 'file') == 2
        try
            fsopts = optimoptions('fsolve', 'Display', 'off', ...
                'FunctionTolerance', 1e-12, 'StepTolerance', 1e-12, 'MaxIterations', 400);
            [lam, fval, exitflag] = fsolve(moment_err, lam, fsopts);
            success = exitflag > 0 && max(abs(fval)) < 1e-8;
        catch
            success = false;
        end
    end

    if ~success
        obj = @(z) sum(moment_err(z).^2);
        fmopts = optimset('Display', 'off', 'TolX', 1e-12, 'TolFun', 1e-12, ...
            'MaxIter', 1000, 'MaxFunEvals', 4000);
        lam = fminsearch(obj, lam, fmopts);
        fval = moment_err(lam);
        success = max(abs(fval)) < 1e-8;
    end

    q_tilt = local_apply_tilt(lam, xgrid_pts, q_base);
    info = struct('success', success, 'lambda', lam(:));
end

function err = local_moment_error(lam, xgrid_pts, q_base, mean_target, second_target)
    q_tilt = local_apply_tilt(lam, xgrid_pts, q_base);
    x_dec = xgrid_pts(:) / 100;
    mean_val   = trapz(xgrid_pts, x_dec .* q_tilt);
    second_val = trapz(xgrid_pts, x_dec.^2 .* q_tilt);
    err = [mean_val - mean_target; second_val - second_target];
end

function q_tilt = local_apply_tilt(lam, xgrid_pts, q_base)
    x_dec = xgrid_pts(:) / 100;
    expo = lam(1) .* x_dec + lam(2) .* (x_dec.^2);
    expo = min(max(expo, -700), 700);
    q_tilt = q_base(:) .* exp(expo);
    mass = trapz(xgrid_pts, q_tilt);
    q_tilt = q_tilt / max(mass, eps);
end
