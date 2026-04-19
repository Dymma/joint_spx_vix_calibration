function [theta, run_info] = run_guyon_joint_calibration(prior, theta0, targets, opts)
% RUN_GUYON_JOINT_CALIBRATION
%
% Outer driver for the Guyon / extended Sinkhorn joint calibration.
% Repeatedly applies guyon_sinkhorn_step(...) until convergence or until
% the maximum number of iterations is reached.
%
% INPUTS
% prior   : struct from build_guyon_prior_from_marginals(...)
% theta0  : initial theta struct
% targets : struct with fields
%   .F1, .FV
%   .K1, .C1
%   .KV, .CV
%   .K2, .C2
%
% opts : optional settings
%   .max_iter = 100
%   .verbose = true
%   .store_history = true
%   .tol_F1 = 1e-6
%   .tol_FV = 1e-6
%   .tol_C1 = 1e-6
%   .tol_CV = 1e-6
%   .tol_C2 = 1e-6
%   .tol_DS = 1e-6
%   .tol_DL = 1e-6
%   .tol_theta = 1e-8
%   .stop_on_theta = false
%   .step_opts = struct()   % forwarded to guyon_sinkhorn_step
%
% OUTPUTS
% theta    : final calibrated theta
% run_info : struct with convergence diagnostics and optional history
%

    if nargin < 4, opts = struct(); end

    if ~isfield(opts,'max_iter'),       opts.max_iter = 100; end
    if ~isfield(opts,'verbose'),        opts.verbose = true; end
    if ~isfield(opts,'store_history'),  opts.store_history = true; end

    if ~isfield(opts,'tol_F1'),         opts.tol_F1 = 1e-6; end
    if ~isfield(opts,'tol_FV'),         opts.tol_FV = 1e-6; end
    if ~isfield(opts,'tol_C1'),         opts.tol_C1 = 1e-6; end
    if ~isfield(opts,'tol_CV'),         opts.tol_CV = 1e-6; end
    if ~isfield(opts,'tol_C2'),         opts.tol_C2 = 1e-6; end
    if ~isfield(opts,'tol_DS'),         opts.tol_DS = 1e-6; end
    if ~isfield(opts,'tol_DL'),         opts.tol_DL = 1e-6; end

    if ~isfield(opts,'tol_theta'),      opts.tol_theta = 1e-8; end
    if ~isfield(opts,'stop_on_theta'),  opts.stop_on_theta = false; end

    if ~isfield(opts,'step_opts'),      opts.step_opts = struct(); end
    if ~isfield(opts.step_opts,'verbose')
        opts.step_opts.verbose = opts.verbose;
    end

    % Ensure target vectors are columns
    targets.K1 = targets.K1(:); targets.C1 = targets.C1(:);
    targets.KV = targets.KV(:); targets.CV = targets.CV(:);
    targets.K2 = targets.K2(:); targets.C2 = targets.C2(:);

    theta = theta0;

    if opts.store_history
        history = initialize_history(opts.max_iter);
    else
        history = [];
    end

    converged = false;
    stop_reason = 'max_iter_reached';
    last_step_info = struct();

    if opts.verbose
        fprintf('\n=============================================\n');
        fprintf('Starting Guyon joint calibration outer loop\n');
        fprintf('max_iter = %d\n', opts.max_iter);
        fprintf('=============================================\n');
    end

    for it = 1:opts.max_iter
        theta_prev = theta;

        [theta, step_info] = guyon_sinkhorn_step(prior, theta_prev, targets, opts.step_opts);
        last_step_info = step_info;

        metrics = compute_metrics(step_info, theta_prev, theta);

        if opts.store_history
            history = store_history_row(history, it, metrics, theta, step_info);
        end

        if opts.verbose
            fprintf('\n[Outer iter %d]\n', it);
            fprintf('  |F1 residual|      = %.3e\n', metrics.abs_F1);
            fprintf('  |FV residual|      = %.3e\n', metrics.abs_FV);
            fprintf('  max |C1 residual|  = %.3e\n', metrics.max_abs_C1);
            fprintf('  max |CV residual|  = %.3e\n', metrics.max_abs_CV);
            fprintf('  max |C2 residual|  = %.3e\n', metrics.max_abs_C2);
            fprintf('  max |PhiDeltaS|    = %.3e\n', metrics.max_abs_DS);
            fprintf('  max |PhiDeltaL|    = %.3e\n', metrics.max_abs_DL);
            fprintf('  theta step inf-norm= %.3e\n', metrics.theta_step_inf);
        end

        % Primary stopping rule: all constraint residuals small
        constraints_ok = ...
            metrics.abs_F1      <= opts.tol_F1 && ...
            metrics.abs_FV      <= opts.tol_FV && ...
            metrics.max_abs_C1  <= opts.tol_C1 && ...
            metrics.max_abs_CV  <= opts.tol_CV && ...
            metrics.max_abs_C2  <= opts.tol_C2 && ...
            metrics.max_abs_DS  <= opts.tol_DS && ...
            metrics.max_abs_DL  <= opts.tol_DL;

        if constraints_ok
            converged = true;
            stop_reason = 'constraint_tolerances_met';
            if opts.verbose
                fprintf('\nConverged: all residual tolerances met at iteration %d.\n', it);
            end
            break;
        end

        % Optional secondary stopping rule: theta changes are tiny
        if opts.stop_on_theta && metrics.theta_step_inf <= opts.tol_theta
            converged = true;
            stop_reason = 'theta_increment_small';
            if opts.verbose
                fprintf('\nStopped: theta increment tolerance met at iteration %d.\n', it);
            end
            break;
        end

        % Detect obvious numerical blow-up
        if ~isfinite(metrics.theta_step_inf) || ~metrics.all_residuals_finite
            converged = false;
            stop_reason = 'non_finite_detected';
            if opts.verbose
                fprintf('\nStopped: non-finite value detected at iteration %d.\n', it);
            end
            break;
        end
    end

    run_info = struct();
    run_info.converged = converged;
    run_info.stop_reason = stop_reason;
    run_info.n_iter = it;
    run_info.final_metrics = metrics;
    run_info.last_step_info = last_step_info;

    if opts.store_history
        run_info.history = trim_history(history, it);
    else
        run_info.history = [];
    end

    if opts.verbose
        fprintf('\n=============================================\n');
        fprintf('Finished Guyon joint calibration\n');
        fprintf('  converged   : %d\n', converged);
        fprintf('  stop_reason : %s\n', stop_reason);
        fprintf('  n_iter      : %d\n', it);
        fprintf('=============================================\n');
    end
end

% History

function history = initialize_history(max_iter)
    nanvec = nan(max_iter,1);

    history = struct();
    history.iter          = nanvec;
    history.abs_F1        = nanvec;
    history.abs_FV        = nanvec;
    history.max_abs_C1    = nanvec;
    history.max_abs_CV    = nanvec;
    history.max_abs_C2    = nanvec;
    history.max_abs_DS    = nanvec;
    history.max_abs_DL    = nanvec;
    history.theta_step_inf = nanvec;

    history.c_norm        = nanvec;
    history.dS0_norm      = nanvec;
    history.dV0_norm      = nanvec;
    history.a1_inf        = nanvec;
    history.aV_inf        = nanvec;
    history.a2_inf        = nanvec;
    history.DeltaS_inf    = nanvec;
    history.DeltaL_inf    = nanvec;

    history.delta_flag_bad_frac = nanvec;
end

function history = store_history_row(history, it, metrics, theta, step_info)
    history.iter(it)           = it;
    history.abs_F1(it)         = metrics.abs_F1;
    history.abs_FV(it)         = metrics.abs_FV;
    history.max_abs_C1(it)     = metrics.max_abs_C1;
    history.max_abs_CV(it)     = metrics.max_abs_CV;
    history.max_abs_C2(it)     = metrics.max_abs_C2;
    history.max_abs_DS(it)     = metrics.max_abs_DS;
    history.max_abs_DL(it)     = metrics.max_abs_DL;
    history.theta_step_inf(it) = metrics.theta_step_inf;

    history.c_norm(it)         = abs(theta.c);
    history.dS0_norm(it)       = abs(theta.dS0);
    history.dV0_norm(it)       = abs(theta.dV0);
    history.a1_inf(it)         = safe_inf_norm(theta.a1);
    history.aV_inf(it)         = safe_inf_norm(theta.aV);
    history.a2_inf(it)         = safe_inf_norm(theta.a2);
    history.DeltaS_inf(it)     = safe_inf_norm(theta.DeltaS(:));
    history.DeltaL_inf(it)     = safe_inf_norm(theta.DeltaL(:));

    flags = step_info.delta_solver_status.flag;
    history.delta_flag_bad_frac(it) = mean(flags(:) <= 0);
end

function history = trim_history(history, n_iter)
    f = fieldnames(history);
    for i = 1:numel(f)
        history.(f{i}) = history.(f{i})(1:n_iter,:);
    end
end

% Metrics

function metrics = compute_metrics(step_info, theta_prev, theta_new)
    r = step_info.residuals;

    metrics = struct();
    metrics.abs_F1 = safe_abs_scalar(r.F1);
    metrics.abs_FV = safe_abs_scalar(r.FV);
    metrics.max_abs_C1 = safe_max_abs(r.C1);
    metrics.max_abs_CV = safe_max_abs(r.CV);
    metrics.max_abs_C2 = safe_max_abs(r.C2);
    metrics.max_abs_DS = safe_max_abs(r.DS);
    metrics.max_abs_DL = safe_max_abs(r.DL);

    metrics.theta_step_inf = theta_difference_inf_norm(theta_prev, theta_new);

    metrics.all_residuals_finite = all(isfinite([
        metrics.abs_F1
        metrics.abs_FV
        metrics.max_abs_C1
        metrics.max_abs_CV
        metrics.max_abs_C2
        metrics.max_abs_DS
        metrics.max_abs_DL
        metrics.theta_step_inf
    ]));
end

function val = theta_difference_inf_norm(thetaA, thetaB)
    pieces = [];

    scalar_fields = {'c','dS0','dV0'};
    for i = 1:numel(scalar_fields)
        f = scalar_fields{i};
        if isfield(thetaA,f) && isfield(thetaB,f)
            pieces(end+1,1) = abs(thetaA.(f) - thetaB.(f)); %#ok<AGROW>
        end
    end

    vector_fields = {'a1','aV','a2','DeltaS','DeltaL'};
    for i = 1:numel(vector_fields)
        f = vector_fields{i};
        if isfield(thetaA,f) && isfield(thetaB,f)
            a = thetaA.(f)(:);
            b = thetaB.(f)(:);
            if numel(a) == numel(b)
                pieces(end+1,1) = max(abs(a - b)); %#ok<AGROW>
            else
                pieces(end+1,1) = Inf; %#ok<AGROW>
            end
        end
    end

    if isempty(pieces)
        val = NaN;
    else
        val = max(pieces);
    end
end

function v = safe_abs_scalar(x)
    if isempty(x)
        v = 0;
    else
        v = abs(x(1));
    end
end

function v = safe_max_abs(x)
    if isempty(x)
        v = 0;
    else
        v = max(abs(x(:)));
    end
end

function v = safe_inf_norm(x)
    if isempty(x)
        v = 0;
    else
        v = norm(x(:), inf);
    end
end