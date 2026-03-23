function [theta_params, info] = guyon_sinkhorn(grid, K1, C1_target, KV, CV_target, ...
    K2, C2_target, F1, FV, F12, delta, opts)
% GUYON_SINKHORN
% Fast faithful implementation of the extended Sinkhorn / Schrödinger
% algorithm for joint SPX/VIX calibration.
%
% Methodology:
%   Sequential updates in the order of the paper note:
%     (30) c
%     (31) D0S
%     (32) D0V
%     (33) a1
%     (34) aV
%     (35) a2
%     (36)-(37) DS, DL
%
% Design:
%   - keeps a current full exponent tensor theta_total
%   - each block update removes only its own old contribution
%   - solves the implicit equation on that reduced tensor
%   - adds back the updated contribution
%   - computes TRUE final errors at the end of each full iteration
%
% Convention:
%   V = VIX in decimal (0.2282 = 22.82%)

    if nargin < 12, opts = struct(); end
    if ~isfield(opts, 'max_iter'), opts.max_iter = 300; end
    if ~isfield(opts, 'tol'),      opts.tol = 1e-6;     end
    if ~isfield(opts, 'verbose'),  opts.verbose = true; end
    if ~isfield(opts, 'skip_tol'), opts.skip_tol = 1e-14; end

    K1 = K1(:); C1_target = C1_target(:);
    KV = KV(:); CV_target = CV_target(:);
    K2 = K2(:); C2_target = C2_target(:);

    nT  = grid.nT;
    nv  = grid.nv;
    nz  = grid.nz;
    nK1 = numel(K1);
    nKV = numel(KV);
    nK2 = numel(K2);

    s1 = grid.s1(:);
    v  = grid.v(:);
    z  = grid.z(:);

    % kernel and base measure
    s1_3 = reshape(s1, [nT,1,1]);
    v_3  = reshape(v,  [1,nv,1]);
    z_3  = reshape(z,  [1,1,nz]);

    sqrt_d = sqrt(delta);
    log_ratio = v_3 .* sqrt_d .* z_3 - 0.5 * v_3.^2 .* delta;
    log_ratio = repmat(log_ratio, [nT,1,1]);

    s2 = F12 .* s1_3 .* exp(log_ratio);
    L_val = -2 / delta .* log_ratio;

    w_s = max(grid.mu1 .* grid.ws, 1e-300);
    w_v = max(grid.muV .* grid.wv, 1e-300);
    w_z = max(grid.wz,              1e-300);

    log_base_w = reshape(log(w_s), [nT,1,1]) + ...
                 reshape(log(w_v), [1,nv,1]) + ...
                 reshape(log(w_z), [1,1,nz]);

    % static payoffs
    pay_s1 = max(s1 - K1', 0);   % nT x nK1
    pay_v  = max(v  - KV', 0);   % nv x nKV

    % local hedges
    hedge_S = zeros(nT,nv,nz);
    hedge_L = zeros(nT,nv,nz);
    for j = 1:nT
        for l = 1:nv
            hedge_S(j,l,:) = squeeze(s2(j,l,:) - F12 * s1(j));
            hedge_L(j,l,:) = squeeze(L_val(j,l,:) - v(l)^2);
        end
    end

    % dual variables
    c   = 0;
    D0S = 0;
    D0V = 0;
    a1  = zeros(nK1,1);
    aV  = zeros(nKV,1);
    a2  = zeros(nK2,1);
    DS  = zeros(nT,nv);
    DL  = zeros(nT,nv);

    % current full exponent WITHOUT log_base_w
    theta_total = zeros(nT,nv,nz);

    err_hist = zeros(opts.max_iter, 7);
    fzero_opts = optimset('Display','off','TolX',1e-12);
    fsolve_opts = optimoptions('fsolve', ...
        'Algorithm','levenberg-marquardt', ...
        'Display','off', ...
        'FunctionTolerance',1e-12, ...
        'StepTolerance',1e-12, ...
        'MaxIterations',100);

    % skip very low-mass local nodes for DS/DL speed
    base_jl_mass = (grid.mu1(:) .* grid.ws(:)) * (grid.muV(:) .* grid.wv(:))';
    active_jl = base_jl_mass > opts.skip_tol * max(base_jl_mass(:));

    % Sinkhorn loop
    for iter = 1:opts.max_iter
        tic_iter = tic;

        % (30) c update
        log_full_no_c = log_base_w + theta_total;
        max_lz = max(log_full_no_c(:));
        log_Z = max_lz + log(sum(exp(log_full_no_c(:) - max_lz)));
        c = -log_Z;
        err_norm = abs(exp(log_Z) - 1);

        % (31) D0S update
        old_D0S_tensor = D0S .* s1_3;
        theta_minus_D0S = theta_total - old_D0S_tensor;
        log_R_s1 = logsumexp_over_vz(log_base_w + theta_minus_D0S);

        f_D0S = @(d) stable_weighted_sum(s1, d .* s1 + log_R_s1) - F1;
        D0S_new = robust_fzero(f_D0S, D0S, fzero_opts, max(abs(s1)));

        D0S = D0S_new;
        theta_total = theta_minus_D0S + D0S .* s1_3;

        err_F1 = abs(stable_weighted_sum(s1, D0S .* s1 + log_R_s1) - F1) / max(F1,1e-12);

        % (32) D0V update
        old_D0V_tensor = D0V .* v_3;
        theta_minus_D0V = theta_total - old_D0V_tensor;
        log_R_v = logsumexp_over_sz(log_base_w + theta_minus_D0V);

        f_D0V = @(d) stable_weighted_sum(v, d .* v + log_R_v) - FV;
        D0V_new = robust_fzero(f_D0V, D0V, fzero_opts, max(abs(v)));

        D0V = D0V_new;
        theta_total = theta_minus_D0V + D0V .* v_3;

        err_FV = abs(stable_weighted_sum(v, D0V .* v + log_R_v) - FV) / max(FV,1e-12);

        % (33) a1 updates
        for i = 1:nK1
            pay_i = pay_s1(:,i);
            old_tensor = a1(i) .* reshape(pay_i, [nT,1,1]);
            theta_minus_ai = theta_total - old_tensor;
            log_R_a1 = logsumexp_over_vz(log_base_w + theta_minus_ai);

            f_a1 = @(a) stable_weighted_sum(pay_i, a .* pay_i + log_R_a1) - C1_target(i);

            ps = max(abs(pay_i(pay_i > 0)));
            if isempty(ps), ps = 1; end

            a1(i) = robust_fzero(f_a1, a1(i), fzero_opts, ps);
            theta_total = theta_minus_ai + a1(i) .* reshape(pay_i, [nT,1,1]);
        end

        % (34) aV updates
        for i = 1:nKV
            pay_i = pay_v(:,i);
            old_tensor = aV(i) .* reshape(pay_i, [1,nv,1]);
            theta_minus_ai = theta_total - old_tensor;
            log_R_aV = logsumexp_over_sz(log_base_w + theta_minus_ai);

            f_aV = @(a) stable_weighted_sum(pay_i, a .* pay_i + log_R_aV) - CV_target(i);

            ps = max(abs(pay_i(pay_i > 0)));
            if isempty(ps), ps = 1; end

            aV(i) = robust_fzero(f_aV, aV(i), fzero_opts, ps);
            theta_total = theta_minus_ai + aV(i) .* reshape(pay_i, [1,nv,1]);
        end

        % (35) a2 updates
        for i = 1:nK2
            pay_i = max(s2 - K2(i), 0);
            old_tensor = a2(i) .* pay_i;
            theta_minus_ai = theta_total - old_tensor;
            log_full_minus_ai = log_base_w + theta_minus_ai;

            f_a2 = @(a) stable_weighted_sum(pay_i(:), a .* pay_i(:) + log_full_minus_ai(:)) - C2_target(i);

            ps = max(abs(pay_i(pay_i > 0)));
            if isempty(ps), ps = 1; end

            a2(i) = robust_fzero(f_a2, a2(i), fzero_opts, ps);
            theta_total = theta_minus_ai + a2(i) .* pay_i;
        end

        % (36)-(37) DS, DL updates
        max_err_DSDL = 0;

        for j = 1:nT
            for l = 1:nv
                if ~active_jl(j,l)
                    continue;
                end

                hS = squeeze(hedge_S(j,l,:));
                hL = squeeze(hedge_L(j,l,:));

                old_local = DS(j,l) .* hS + DL(j,l) .* hL;
                theta_rest = squeeze(theta_total(j,l,:)) - old_local;
                log_wz_rest = squeeze(log_base_w(j,l,:)) + theta_rest;

                sys = @(x) phi_DSDL_stable_local(x, log_wz_rest, hS, hL);

                x0 = [DS(j,l); DL(j,l)];
                try
                    [x_sol, fval] = fsolve(sys, x0, fsolve_opts);
                    DS(j,l) = x_sol(1);
                    DL(j,l) = x_sol(2);
                    theta_total(j,l,:) = theta_rest + DS(j,l) .* hS + DL(j,l) .* hL;
                    max_err_DSDL = max(max_err_DSDL, norm(fval));
                catch
                    % keep previous values
                end
            end
        end

        % final pricing errors for this iterate
        log_full = log_base_w + theta_total;

        log_R_s1_true = logsumexp_over_vz(log_full);
        log_R_v_true  = logsumexp_over_sz(log_full);

        max_err_a1_true = 0;
        for i = 1:nK1
            fitted = stable_weighted_sum(max(s1 - K1(i), 0), log_R_s1_true);
            if C1_target(i) > 1e-10
                max_err_a1_true = max(max_err_a1_true, abs(fitted - C1_target(i)) / C1_target(i));
            end
        end

        max_err_aV_true = 0;
        for i = 1:nKV
            fitted = stable_weighted_sum(max(v - KV(i), 0), log_R_v_true);
            if CV_target(i) > 1e-10
                max_err_aV_true = max(max_err_aV_true, abs(fitted - CV_target(i)) / CV_target(i));
            end
        end

        max_err_a2_true = 0;
        for i = 1:nK2
            fitted = stable_weighted_sum(max(s2(:) - K2(i), 0), log_full(:));
            if C2_target(i) > 1e-10
                max_err_a2_true = max(max_err_a2_true, abs(fitted - C2_target(i)) / C2_target(i));
            end
        end

        elapsed = toc(tic_iter);

        err_hist(iter,:) = [err_norm, err_F1, err_FV, ...
                            max_err_a1_true, max_err_aV_true, ...
                            max_err_a2_true, max_err_DSDL];

        if opts.verbose
            fprintf('Iter %3d | norm=%.2e F1=%.2e FV=%.2e S1=%.2e VIX=%.2e S2=%.2e DSDL=%.2e [%.1fs]\n', ...
                iter, err_norm, err_F1, err_FV, ...
                max_err_a1_true, max_err_aV_true, max_err_a2_true, max_err_DSDL, elapsed);
        end

        if max([max_err_a1_true, max_err_aV_true, max_err_a2_true]) < opts.tol ...
                && max_err_DSDL < opts.tol
            if opts.verbose
                fprintf('\nConverged after %d iterations (tol=%.1e)\n', iter, opts.tol);
            end
            break;
        end
    end

    % Final normalization
    log_full_no_c = log_base_w + theta_total;
    max_lz = max(log_full_no_c(:));
    log_Z = max_lz + log(sum(exp(log_full_no_c(:) - max_lz)));
    c = -log_Z;

    theta = theta_total + c;

    theta_params.c   = c;
    theta_params.D0S = D0S;
    theta_params.D0V = D0V;
    theta_params.a1  = a1;
    theta_params.aV  = aV;
    theta_params.a2  = a2;
    theta_params.DS  = DS;
    theta_params.DL  = DL;
    theta_params.theta = theta;

    info.err_hist    = err_hist(1:min(iter, opts.max_iter), :);
    info.grid        = grid;
    info.s2          = s2;
    info.L_val       = L_val;
    info.log_base_w  = log_base_w;
    info.K1 = K1; info.KV = KV; info.K2 = K2;
    info.C1_target = C1_target; info.CV_target = CV_target; info.C2_target = C2_target;
    info.F1 = F1; info.FV = FV; info.F12 = F12; info.delta = delta;
    info.active_jl = active_jl;

    if opts.verbose
        fprintf('  Sinkhorn statistics: \n');
        fprintf('  iterations:  %d\n', min(iter, opts.max_iter));
        fprintf('  max S1 err:  %.2e\n', max_err_a1_true);
        fprintf('  max VIX err: %.2e\n', max_err_aV_true);
        fprintf('  max S2 err:  %.2e\n', max_err_a2_true);
        fprintf('  max DSDL:    %.2e\n', max_err_DSDL);
        fprintf('  DSDL nodes:  %d solved (of %d)\n', sum(active_jl(:)), nT*nv);
    end
end

% Auxiliary Functions
function log_R = logsumexp_over_vz(log_arr)
    nT = size(log_arr,1);
    log_R = zeros(nT,1);
    for j = 1:nT
        slice = reshape(log_arr(j,:,:), [], 1);
        mx = max(slice);
        if isfinite(mx)
            log_R(j) = mx + log(sum(exp(slice - mx)));
        else
            log_R(j) = -inf;
        end
    end
end

function log_R = logsumexp_over_sz(log_arr)
    nv = size(log_arr,2);
    log_R = zeros(nv,1);
    for l = 1:nv
        slice = reshape(log_arr(:,l,:), [], 1);
        mx = max(slice);
        if isfinite(mx)
            log_R(l) = mx + log(sum(exp(slice - mx)));
        else
            log_R(l) = -inf;
        end
    end
end

function val = stable_weighted_sum(g, log_w)
    g = g(:);
    log_w = log_w(:);

    mask = (g ~= 0) & isfinite(log_w);
    if ~any(mask)
        val = 0;
        return;
    end

    g_m = g(mask);
    lw_m = log_w(mask);
    mx = max(lw_m);
    val = sum(g_m .* exp(lw_m - mx)) * exp(mx);
end

function x = robust_fzero(f, x0, fz_opts, pay_scale)
    if nargin < 4 || pay_scale <= 0
        pay_scale = 1;
    end
    max_a = 15 / pay_scale;

    try
        x = fzero(f, x0, fz_opts);
        if isfinite(x) && abs(x) < 1e10
            return;
        end
    catch
    end

    fracs = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0];
    for frac = fracs
        b = frac * max_a;
        try
            fa = f(-b);
            fb = f(b);
            if isfinite(fa) && isfinite(fb) && fa * fb < 0
                x = fzero(f, [-b, b], fz_opts);
                if isfinite(x)
                    return;
                end
            end
        catch
        end
    end

    x = x0;
end

function F = phi_DSDL_stable_local(x, log_wz_rest, hedge_S, hedge_L)
    ds = x(1);
    dl = x(2);

    log_full = log_wz_rest + ds .* hedge_S + dl .* hedge_L;
    mx = max(log_full);

    if ~isfinite(mx)
        F = [0;0];
        return;
    end

    exp_shifted = exp(log_full - mx);
    Z = sum(exp_shifted);

    if Z <= 0
        F = [0;0];
        return;
    end

    F = [sum(hedge_S .* exp_shifted) / Z;
         sum(hedge_L .* exp_shifted) / Z];
end