function [theta_new, step_info] = guyon_sinkhorn_step(prior, theta_prev, targets, opts)

    if nargin < 4, opts = struct(); end
    if ~isfield(opts,'verbose'),           opts.verbose = true; end
    if ~isfield(opts,'fzero_tol'),         opts.fzero_tol = 1e-10; end
    if ~isfield(opts,'root_max_expand'),   opts.root_max_expand = 20; end
    if ~isfield(opts,'root_init_step'),    opts.root_init_step = 1; end
    if ~isfield(opts,'lm_use_lsqnonlin'),  opts.lm_use_lsqnonlin = true; end
    if ~isfield(opts,'lm_tol'),            opts.lm_tol = 1e-10; end
    if ~isfield(opts,'lm_maxit'),          opts.lm_maxit = 100; end
    if ~isfield(opts,'delta_damping'),     opts.delta_damping = 1.0; end
    if ~isfield(opts,'delta_backtrack_max'), opts.delta_backtrack_max = 12; end
    if ~isfield(opts,'delta_step_cap'),    opts.delta_step_cap = 25; end
    if ~isfield(opts,'final_c_normalization'), opts.final_c_normalization = false; end
    if ~isfield(opts,'scalar_damping'),   opts.scalar_damping = 0.5; end
    % Per-constraint damping - fall back to scalar_damping if not set.
    % Linear-payoff constraints (dS0, dV0) can safely use full steps (1.0)
    % since their Phi function is strictly monotone with no oscillatory coupling.
    if ~isfield(opts,'dS0_damping'), opts.dS0_damping = opts.scalar_damping; end
    if ~isfield(opts,'dV0_damping'), opts.dV0_damping = opts.scalar_damping; end
    if ~isfield(opts,'a1_damping'),  opts.a1_damping  = opts.scalar_damping; end
    if ~isfield(opts,'aV_damping'),  opts.aV_damping  = opts.scalar_damping; end
    if ~isfield(opts,'a2_damping'),  opts.a2_damping  = opts.scalar_damping; end
    if ~isfield(opts,'final_marginal_sweeps'), opts.final_marginal_sweeps = 0; end

    theta_new = theta_prev;
    targets.K1 = targets.K1(:); targets.C1 = targets.C1(:);
    targets.KV = targets.KV(:); targets.CV = targets.CV(:);
    targets.K2 = targets.K2(:); targets.C2 = targets.C2(:);
    targets.Type1 = target_option_types(targets, 'Type1', numel(targets.K1));
    targets.Type2 = target_option_types(targets, 'Type2', numel(targets.K2));
    theta_new.K1 = targets.K1;
    theta_new.KV = targets.KV;
    theta_new.K2 = targets.K2;
    theta_new.Type1 = targets.Type1;
    theta_new.Type2 = targets.Type2;

    root_status       = struct();
    delta_solver_status = struct();

    % Precompute fixed grid shapes
    s1_vec = prior.s1_grid(:);              % [nS1 x 1]
    v_vec  = prior.v_grid(:);               % [nV  x 1]
    s2     = prior.s2_grid;                 % [nS1 x nV x nZ]
    Lratio = prior.L_grid;                  % [nS1 x nV x nZ]
    mu_bar = prior.joint_mass;              % [nS1 x nV x nZ]
    F12    = prior.F12;
    nS1    = numel(s1_vec);
    nV     = numel(v_vec);

    S1 = reshape(s1_vec, [nS1,1,1]);
    V  = reshape(v_vec,  [1,nV,1]);
    payoff1_mat = option_payoff_matrix(s1_vec, targets.K1, targets.Type1);      % [nS1 x nK1]
    payoffV_mat = max(v_vec  - targets.KV(:)', 0);      % [nV  x nKV]

    log_wm = compute_log_weighted_mass(prior, theta_new);


    % (30) Explicit update for c

    log_mass = logsumexp_all(log_wm);
    theta_new.c = theta_new.c - log_mass;
    log_wm = log_wm - log_mass;

    if opts.verbose
        fprintf('\n[Sinkhorn step] Updated c = %.12g\n', theta_new.c);
    end


    % (31) Solve for dS0: Phi_dS0 = F1
    % Phi_dS0(x) = sum_j [ exp(x*s1_j) * s1_j * B_dS0(j) ]
    % where B_dS0(j) = sum_{l,k}( wm_base(j,l,k) )
    % and   wm_base  = wm / exp(dS0_current * s1_j)

    payoffS1 = S1;
    base_dS0_log = log_wm - theta_new.dS0 .* payoffS1;
    f_dS0 = @(x) stable_tilted_payoff_sum(base_dS0_log, payoffS1, x) - targets.F1;
    [solved_dS0, rs_dS0] = solve_scalar_root_monotone(f_dS0, theta_new.dS0, max(s1_vec), opts);
    root_status.dS0 = rs_dS0;
    theta_new.dS0 = theta_new.dS0 + opts.dS0_damping * (solved_dS0 - theta_new.dS0);

    % Update log_wm with new dS0
    log_wm = base_dS0_log + theta_new.dS0 .* payoffS1;

    if opts.verbose
        fprintf('[Sinkhorn step] Updated dS0 = %.12g | residual = %.3e\n', ...
            theta_new.dS0, f_dS0(theta_new.dS0));
    end


    % (32) Solve for dV0: Phi_dV0 = FV
    % Phi_dV0(x) = sum_l [ exp(x*v_l) * v_l * B_dV0(l) ]

    payoffV = V;
    base_dV0_log = log_wm - theta_new.dV0 .* payoffV;
    f_dV0 = @(x) stable_tilted_payoff_sum(base_dV0_log, payoffV, x) - targets.FV;
    [solved_dV0, rs_dV0] = solve_scalar_root_monotone(f_dV0, theta_new.dV0, max(v_vec), opts);
    root_status.dV0 = rs_dV0;
    theta_new.dV0 = theta_new.dV0 + opts.dV0_damping * (solved_dV0 - theta_new.dV0);

    log_wm = base_dV0_log + theta_new.dV0 .* payoffV;

    if opts.verbose
        fprintf('[Sinkhorn step] Updated dV0 = %.12g | residual = %.3e\n', ...
            theta_new.dV0, f_dV0(theta_new.dV0));
    end


    % (33) Sequential updates for a1(i)
    % payoff1_i(j) is the selected SPX T1 call/put payoff.
    % Phi1(K_i, x) = sum_j [ p_i(j) * exp(x*p_i(j)) * B_a1i(j) ]

    nK1 = numel(targets.K1);
    root_status.a1 = cell(nK1,1);

    for i = 1:nK1
        Ci = targets.C1(i);
        pi = payoff1_mat(:, i);                         % [nS1 x 1]

        % Factor out current a1(i) contribution
        pi3 = reshape(pi,[nS1,1,1]);
        base_a1i_log = log_wm - theta_new.a1(i) .* pi3;
        f_ai = @(x) stable_tilted_payoff_sum(base_a1i_log, pi3, x) - Ci;
        [solved_a1i, rs_ai] = solve_scalar_root_monotone(f_ai, theta_new.a1(i), max(pi), opts);
        root_status.a1{i} = rs_ai;
        theta_new.a1(i) = theta_new.a1(i) + opts.a1_damping * (solved_a1i - theta_new.a1(i));

        % Update log_wm
        log_wm = base_a1i_log + theta_new.a1(i) .* pi3;

        if opts.verbose && (mod(i, max(1,ceil(nK1/10)))==0 || i==nK1)
            fprintf('[Sinkhorn step] a1 %d/%d updated | residual = %.3e\n', ...
                i, nK1, f_ai(theta_new.a1(i)));
        end
    end


    % (34) Sequential updates for aV(i)
    % payoffV_i(l) = max(v_l - KV_i, 0) - only l-dependent

    nKV = numel(targets.KV);
    root_status.aV = cell(nKV,1);

    for i = 1:nKV
        Ci = targets.CV(i);
        pi = payoffV_mat(:, i);                          % [nV x 1]

        pi3 = reshape(pi,[1,nV,1]);
        base_aVi_log = log_wm - theta_new.aV(i) .* pi3;
        f_ai = @(x) stable_tilted_payoff_sum(base_aVi_log, pi3, x) - Ci;
        [solved_aVi, rs_ai] = solve_scalar_root_monotone(f_ai, theta_new.aV(i), max(pi), opts);
        root_status.aV{i} = rs_ai;
        theta_new.aV(i) = theta_new.aV(i) + opts.aV_damping * (solved_aVi - theta_new.aV(i));

        log_wm = base_aVi_log + theta_new.aV(i) .* pi3;

        if opts.verbose && (mod(i, max(1,ceil(nKV/10)))==0 || i==nKV)
            fprintf('[Sinkhorn step] aV %d/%d updated | residual = %.3e\n', ...
                i, nKV, f_ai(theta_new.aV(i)));
        end
    end


    % (35) Sequential updates for a2(i), using selected SPX T2 call/put payoffs.

    nK2 = numel(targets.K2);
    root_status.a2 = cell(nK2,1);

    for i = 1:nK2
        Ki = targets.K2(i);
        Ci = targets.C2(i);
        p2 = option_payoff_grid(s2, Ki, targets.Type2{i});                           % [nS1 x nV x nZ]

        % Guard: reset if previous solve left a NaN
        if ~isfinite(theta_new.a2(i))
            theta_new.a2(i) = 0;
        end
        a2i_prev = theta_new.a2(i);

        % Factor out current a2(i) contribution - use multiply form to avoid Inf/Inf
        base_a2i_log  = log_wm - a2i_prev .* p2;

        % Objective in log-space for numerical stability
        f_ai = @(x) stable_tilted_payoff_sum(base_a2i_log, p2, x) - Ci;

        [solved_a2i, rs_ai] = solve_scalar_root_monotone(f_ai, a2i_prev, max(p2(:)), opts);
        root_status.a2{i} = rs_ai;

        % Guard: if solve failed, keep a2(i) at prev value and leave wm unchanged
        if ~isfinite(solved_a2i)
            theta_new.a2(i) = a2i_prev;
            log_wm = base_a2i_log + a2i_prev .* p2;
        else
            theta_new.a2(i) = a2i_prev + opts.a2_damping * (solved_a2i - a2i_prev);
            log_wm = base_a2i_log + theta_new.a2(i) .* p2;
        end

        if opts.verbose && (mod(i, max(1,ceil(nK2/10)))==0 || i==nK2)
            fprintf('[Sinkhorn step] a2 %d/%d updated | residual = %.3e\n', ...
                i, nK2, f_ai(theta_new.a2(i)));
        end
    end

    % (36)-(37) Pointwise solve for DeltaS(j,l), DeltaL(j,l)

    delta_solver_status.flag    = zeros(nS1,nV);
    delta_solver_status.resnorm = zeros(nS1,nV);

    for j = 1:nS1
        for l = 1:nV
            x0  = [theta_new.DeltaS(j,l); theta_new.DeltaL(j,l)];
            fun2 = @(x) phi_delta_system_fast(x, j, l, ...
                theta_new, s2, Lratio, mu_bar, F12, S1, V, prior);

            [xsol, ds] = solve_2d_system(fun2, x0, opts);
            [xupd, ds] = accept_damped_delta_update(fun2, x0, xsol, ds, opts);

            theta_new.DeltaS(j,l) = xupd(1);
            theta_new.DeltaL(j,l) = xupd(2);

            delta_solver_status.flag(j,l)    = ds.flag;
            delta_solver_status.resnorm(j,l) = ds.resnorm;
        end

        if opts.verbose && (mod(j, max(1,ceil(nS1/10)))==0 || j==nS1)
            fprintf('[Sinkhorn step] Delta rows %d/%d done\n', j, nS1);
        end
    end

    % The Delta solve is conditional in S2|S1,V and does not depend on the
    % S1/V-only scalar coordinates. Re-closing the S1/V scalar block here is
    % therefore still a Sinkhorn coordinate projection, not a new constraint.
    for sweep = 1:max(0, round(opts.final_marginal_sweeps))
        [theta_new, rs_final] = run_s1_v_marginal_scalar_sweep(prior, theta_new, targets, opts);
        root_status.final_marginal{sweep,1} = rs_final;
        if opts.verbose
            fprintf('[Sinkhorn step] Final S1/V marginal scalar sweep %d/%d done\n', ...
                sweep, round(opts.final_marginal_sweeps));
        end
    end

    % Optional reporting normalization. The paper's Sinkhorn cycle updates c
    % at equation (30), i.e. at the start of the next coordinate cycle.
    if opts.final_c_normalization
        log_wm_end = compute_log_weighted_mass(prior, theta_new);
        log_mass_end = logsumexp_all(log_wm_end);
        if isfinite(log_mass_end)
            theta_new.c = theta_new.c - log_mass_end;
            if opts.verbose
                fprintf('[Sinkhorn step] Final c normalization | log mass before = %.12g\n', log_mass_end);
            end
        end
    end

    % Final Diagnostics
    phi_after = guyon_phi_functions(prior, theta_new);

    residuals        = struct();
    residuals.mass   = sum(phi_after.weighted_mass(:)) - 1;
    residuals.F1     = phi_after.Phi_dS0 - targets.F1;
    residuals.FV     = phi_after.Phi_dV0 - targets.FV;
    residuals.C1     = phi_after.Phi1_vals - targets.C1;
    residuals.CV     = phi_after.PhiV_vals - targets.CV;
    residuals.C2     = phi_after.Phi2_vals - targets.C2;
    residuals.DS     = phi_after.PhiDeltaS;
    residuals.DL     = phi_after.PhiDeltaL;

    step_info                      = struct();
    step_info.phi_after            = phi_after;
    step_info.residuals            = residuals;
    step_info.root_status          = root_status;
    step_info.delta_solver_status  = delta_solver_status;

    if opts.verbose
        fprintf('\n[Sinkhorn step] End-of-step residuals:\n');
        fprintf('  mass residual         = %.3e\n', residuals.mass);
        fprintf('  F1 residual           = %.3e\n', residuals.F1);
        fprintf('  FV residual           = %.3e\n', residuals.FV);
        if ~isempty(residuals.C1)
            fprintf('  max |C1 residual|     = %.3e\n', max(abs(residuals.C1)));
        end
        if ~isempty(residuals.CV)
            fprintf('  max |CV residual|     = %.3e\n', max(abs(residuals.CV)));
        end
        if ~isempty(residuals.C2)
            fprintf('  max |C2 residual|     = %.3e\n', max(abs(residuals.C2)));
        end
        fprintf('  max |PhiDeltaS|       = %.3e\n', max(abs(residuals.DS(:))));
        fprintf('  max |PhiDeltaL|       = %.3e\n', max(abs(residuals.DL(:))));
    end
end


% LOCAL HELPERS

function [theta_new, root_status] = run_s1_v_marginal_scalar_sweep(prior, theta_new, targets, opts)
    root_status = struct();

    s1_vec = prior.s1_grid(:);
    v_vec  = prior.v_grid(:);
    nS1 = numel(s1_vec);
    nV  = numel(v_vec);

    S1 = reshape(s1_vec, [nS1,1,1]);
    V  = reshape(v_vec,  [1,nV,1]);

    targets.K1 = targets.K1(:);
    targets.C1 = targets.C1(:);
    targets.KV = targets.KV(:);
    targets.CV = targets.CV(:);
    targets.Type1 = target_option_types(targets, 'Type1', numel(targets.K1));

    log_wm = compute_log_weighted_mass(prior, theta_new);
    log_mass = logsumexp_all(log_wm);
    theta_new.c = theta_new.c - log_mass;
    log_wm = log_wm - log_mass;

    payoffS1 = S1;
    base_dS0_log = log_wm - theta_new.dS0 .* payoffS1;
    f_dS0 = @(x) stable_tilted_payoff_sum(base_dS0_log, payoffS1, x) - targets.F1;
    [solved_dS0, rs_dS0] = solve_scalar_root_monotone(f_dS0, theta_new.dS0, max(s1_vec), opts);
    root_status.dS0 = rs_dS0;
    theta_new.dS0 = theta_new.dS0 + opts.dS0_damping * (solved_dS0 - theta_new.dS0);
    log_wm = base_dS0_log + theta_new.dS0 .* payoffS1;

    payoff1_mat = option_payoff_matrix(s1_vec, targets.K1, targets.Type1);
    root_status.a1 = cell(numel(targets.K1), 1);
    for i = 1:numel(targets.K1)
        pi = payoff1_mat(:, i);
        pi3 = reshape(pi, [nS1,1,1]);
        base_a1i_log = log_wm - theta_new.a1(i) .* pi3;
        f_ai = @(x) stable_tilted_payoff_sum(base_a1i_log, pi3, x) - targets.C1(i);
        [solved_a1i, rs_ai] = solve_scalar_root_monotone(f_ai, theta_new.a1(i), max(pi), opts);
        root_status.a1{i} = rs_ai;
        theta_new.a1(i) = theta_new.a1(i) + opts.a1_damping * (solved_a1i - theta_new.a1(i));
        log_wm = base_a1i_log + theta_new.a1(i) .* pi3;
    end

    % Close the S1 block on the forward constraint. The option coordinates
    % above share the same marginal and can move the forward slightly.
    base_dS0_log = log_wm - theta_new.dS0 .* payoffS1;
    f_dS0 = @(x) stable_tilted_payoff_sum(base_dS0_log, payoffS1, x) - targets.F1;
    [solved_dS0, rs_dS0_close] = solve_scalar_root_monotone(f_dS0, theta_new.dS0, max(s1_vec), opts);
    root_status.dS0_close = rs_dS0_close;
    theta_new.dS0 = theta_new.dS0 + opts.dS0_damping * (solved_dS0 - theta_new.dS0);
    log_wm = base_dS0_log + theta_new.dS0 .* payoffS1;

    payoffV = V;
    base_dV0_log = log_wm - theta_new.dV0 .* payoffV;
    f_dV0 = @(x) stable_tilted_payoff_sum(base_dV0_log, payoffV, x) - targets.FV;
    [solved_dV0, rs_dV0] = solve_scalar_root_monotone(f_dV0, theta_new.dV0, max(v_vec), opts);
    root_status.dV0 = rs_dV0;
    theta_new.dV0 = theta_new.dV0 + opts.dV0_damping * (solved_dV0 - theta_new.dV0);
    log_wm = base_dV0_log + theta_new.dV0 .* payoffV;

    payoffV_mat = max(v_vec - targets.KV(:)', 0);
    root_status.aV = cell(numel(targets.KV), 1);
    for i = 1:numel(targets.KV)
        pi = payoffV_mat(:, i);
        pi3 = reshape(pi, [1,nV,1]);
        base_aVi_log = log_wm - theta_new.aV(i) .* pi3;
        f_ai = @(x) stable_tilted_payoff_sum(base_aVi_log, pi3, x) - targets.CV(i);
        [solved_aVi, rs_ai] = solve_scalar_root_monotone(f_ai, theta_new.aV(i), max(pi), opts);
        root_status.aV{i} = rs_ai;
        theta_new.aV(i) = theta_new.aV(i) + opts.aV_damping * (solved_aVi - theta_new.aV(i));
        log_wm = base_aVi_log + theta_new.aV(i) .* pi3;
    end

    % Close the VIX block on the future constraint for the same reason.
    base_dV0_log = log_wm - theta_new.dV0 .* payoffV;
    f_dV0 = @(x) stable_tilted_payoff_sum(base_dV0_log, payoffV, x) - targets.FV;
    [solved_dV0, rs_dV0_close] = solve_scalar_root_monotone(f_dV0, theta_new.dV0, max(v_vec), opts);
    root_status.dV0_close = rs_dV0_close;
    theta_new.dV0 = theta_new.dV0 + opts.dV0_damping * (solved_dV0 - theta_new.dV0);
end


function wm = compute_weighted_mass(prior, theta)
% Full weighted_mass rebuild - only used at the start of each outer step
    phi = guyon_phi_functions(prior, theta);
    wm  = phi.weighted_mass;
end

function log_wm = compute_log_weighted_mass(prior, theta)
    % Build the log weights without clipping theta. The scalar coordinate
    % updates factor out the current coordinate from this tensor; doing that
    % after clipping would change the Sinkhorn equations being solved.
    s1     = prior.s1_grid(:);
    v      = prior.v_grid(:);
    s2     = prior.s2_grid;
    Lratio = prior.L_grid;
    F12    = prior.F12;

    nS1 = numel(s1);
    nV  = numel(v);

    S1 = reshape(s1, [nS1, 1, 1]);
    V  = reshape(v,  [1, nV, 1]);

    theta_tensor = theta.c + theta.dS0 .* S1 + theta.dV0 .* V;

    if isfield(theta, 'K1') && ~isempty(theta.K1)
        type1 = target_option_types(theta, 'Type1', numel(theta.K1));
        payoff1 = option_payoff_matrix(s1, theta.K1(:), type1) * theta.a1(:);
        theta_tensor = theta_tensor + reshape(payoff1, [nS1, 1, 1]);
    end

    if isfield(theta, 'KV') && ~isempty(theta.KV)
        payoffV = max(v - theta.KV(:)', 0) * theta.aV(:);
        theta_tensor = theta_tensor + reshape(payoffV, [1, nV, 1]);
    end

    if isfield(theta, 'K2') && ~isempty(theta.K2)
        type2 = target_option_types(theta, 'Type2', numel(theta.K2));
        a2_term = zeros(size(s2));
        for i = 1:numel(theta.K2)
            a2_term = a2_term + theta.a2(i) .* option_payoff_grid(s2, theta.K2(i), type2{i});
        end
        theta_tensor = theta_tensor + a2_term;
    end

    theta_tensor = theta_tensor ...
        + theta.DeltaS .* (s2 - F12 .* S1) ...
        + theta.DeltaL .* (Lratio - V.^2);

    log_mu = -inf(size(prior.joint_mass));
    positive_mass = prior.joint_mass > 0;
    log_mu(positive_mass) = log(prior.joint_mass(positive_mass));
    log_wm = log_mu + theta_tensor;
end

function F = phi_delta_system_fast(x, j, l, theta, s2, Lratio, mu_bar, F12, S1, V, prior)
% 2D residual for (DeltaS(j,l), DeltaL(j,l)) using only the k-slice

    dS = x(1);  dL = x(2);

    % k-slice at (j,l): [nZ x 1]
    s2_jl   = squeeze(s2(j,l,:));
    L_jl    = squeeze(Lratio(j,l,:));
    mu_jl   = squeeze(mu_bar(j,l,:));

    % a2 payoff at this (j,l) slice
    if ~isempty(theta.K2)
        K2r  = theta.K2(:)';                             % [1 x nK2]
        type2 = target_option_types(theta, 'Type2', numel(theta.K2));
        p2   = option_payoff_matrix(s2_jl, K2r(:), type2); % [nZ x nK2]
        a2_term = p2 * theta.a2(:);                      % [nZ x 1]
    else
        a2_term = zeros(size(s2_jl));
    end

    v2  = prior.v_grid(l)^2;
    s1j = prior.s1_grid(j);

    rS = s2_jl - F12*s1j;
    rL = L_jl - v2;
    cond_arg = a2_term + dS .* rS + dL .* rL;
    cond_exp = exp(cap_exp_arg(cond_arg - max(cond_arg)));

    % Normalize the prior bridge weights along k and solve the actual
    % conditional expectation residuals. This has the same exact roots as the
    % zero-numerator form, but gives the nonlinear solver the same scaled
    % quantities that are reported in the methodology diagnostics.
    denom  = sum(mu_jl);
    cond_w = mu_jl / max(denom, eps);
    tilted_w = cond_w .* cond_exp;
    tilted_denom = max(sum(tilted_w), realmin('double'));

    F = [ sum(tilted_w .* rS) / tilted_denom ;
          sum(tilted_w .* rL) / tilted_denom ];
end

function types = target_option_types(obj, field_name, n)
    if n == 0
        types = cell(0, 1);
        return;
    end
    if isfield(obj, field_name) && ~isempty(obj.(field_name))
        types = obj.(field_name);
    else
        types = repmat({'c'}, n, 1);
    end

    types = cellstr(lower(strtrim(string(types(:)))));
    if numel(types) == 1 && n > 1
        types = repmat(types, n, 1);
    end
    if numel(types) ~= n
        error('%s must have length %d.', field_name, n);
    end
    if any(~ismember(types, {'c', 'p'}))
        error('%s must contain only ''c'' or ''p''.', field_name);
    end
end

function payoff = option_payoff_matrix(x, K, types)
    x = x(:);
    K = K(:);
    types = target_option_types(struct('Type', {types}), 'Type', numel(K));

    payoff = zeros(numel(x), numel(K));
    is_call = strcmp(types, 'c');
    if any(is_call)
        payoff(:, is_call) = max(bsxfun(@minus, x, K(is_call)'), 0);
    end
    if any(~is_call)
        payoff(:, ~is_call) = max(bsxfun(@minus, K(~is_call)', x), 0);
    end
end

function payoff = option_payoff_grid(x, K, type)
    if strcmpi(type, 'c')
        payoff = max(x - K, 0);
    elseif strcmpi(type, 'p')
        payoff = max(K - x, 0);
    else
        error('Unknown option type: %s', type);
    end
end


% SCALAR ROOT SOLVER WITH AUTO-BRACKETING


function [xstar, info] = solve_scalar_root_bracketed(fun, x0, opts)
    info = struct('method','','bracket',[NaN NaN],'flag',0,'fval',NaN);

    f0 = fun(x0);
    if ~isfinite(f0)
        x0 = 0;
        f0 = fun(x0);
    end
    if abs(f0) < opts.fzero_tol
        xstar = x0;
        info.method  = 'already_at_root';
        info.bracket = [x0 x0];
        info.flag    = 1;
        info.fval    = f0;
        return;
    end

    step = opts.root_init_step;
    a = x0 - step;
    b = x0 + step;
    fa = fun(a);
    fb = fun(b);

    expanded = false;
    for it = 1:opts.root_max_expand
        if isfinite(fa) && isfinite(fb) && fa*fb <= 0
            expanded = true;
            break;
        end
        step = 2 * step;
        a  = x0 - step;  b  = x0 + step;
        fa = fun(a);      fb = fun(b);
    end

    if expanded
        try
            xstar        = fzero(fun, [a b]);
            info.method  = 'fzero_bracket';
            info.bracket = [a b];
            info.flag    = 1;
            info.fval    = fun(xstar);
            return;
        catch
        end
    end

    try
        xstar        = fzero(fun, x0);
        info.method  = 'fzero_x0';
        info.bracket = [NaN NaN];
        info.flag    = 2;
        info.fval    = fun(xstar);
        return;
    catch
    end

    % Final fallback: return best among tested points
    vals = [f0, fa, fb];
    xs   = [x0,  a,  b];
    [~, idx] = min(abs(vals));
    xstar        = xs(idx);
    info.method  = 'fallback_best_point';
    info.bracket = [a b];
    info.flag    = -1;
    info.fval    = vals(idx);
end

function [xstar, info] = solve_scalar_root_monotone(fun, x0, payoff_scale, opts)
    if nargin < 3 || ~isfinite(payoff_scale) || payoff_scale <= 0
        payoff_scale = 1;
    end

    info = struct('method','','bracket',[NaN NaN],'flag',0,'fval',NaN);

    f0 = fun(x0);
    if ~isfinite(f0)
        x0 = 0;
        f0 = fun(x0);
    end
    if abs(f0) < opts.fzero_tol
        xstar = x0;
        info.method  = 'already_at_root';
        info.bracket = [x0 x0];
        info.flag    = 1;
        info.fval    = f0;
        return;
    end

    step0 = max(opts.root_init_step / payoff_scale, 1e-8);
    a = x0;
    b = x0;
    fa = f0;
    fb = f0;

    if f0 > 0
        a = x0 - step0;
        fa = fun(a);
        for it = 1:opts.root_max_expand
            if isfinite(fa) && fa <= 0
                break;
            end
            step0 = 2 * step0;
            a = x0 - step0;
            fa = fun(a);
        end
    else
        b = x0 + step0;
        fb = fun(b);
        for it = 1:opts.root_max_expand
            if isfinite(fb) && fb >= 0
                break;
            end
            step0 = 2 * step0;
            b = x0 + step0;
            fb = fun(b);
        end
    end

    if ~(isfinite(fa) && isfinite(fb) && fa <= 0 && fb >= 0)
        [xstar, info] = solve_scalar_root_bracketed(fun, x0, opts);
        info.method = ['fallback_', info.method];
        return;
    end

    for it = 1:80
        mid = 0.5 * (a + b);
        fm = fun(mid);

        if ~isfinite(fm)
            break;
        end
        if abs(fm) < opts.fzero_tol
            xstar = mid;
            info.method  = 'bisection_monotone';
            info.bracket = [a b];
            info.flag    = 1;
            info.fval    = fm;
            return;
        end

        if fm > 0
            b = mid;
            fb = fm;
        else
            a = mid;
            fa = fm;
        end

        if abs(b - a) <= max(opts.fzero_tol, 1e-12)
            xstar = 0.5 * (a + b);
            info.method  = 'bisection_monotone';
            info.bracket = [a b];
            info.flag    = 2;
            info.fval    = fun(xstar);
            return;
        end
    end

    xstar = 0.5 * (a + b);
    info.method  = 'bisection_monotone';
    info.bracket = [a b];
    info.flag    = 2;
    info.fval    = fun(xstar);
end


% 2D SOLVER FOR DELTAS


function [xsol, info] = solve_2d_system(fun, x0, opts)
    info = struct('method','','flag',0,'resnorm',NaN);

    if opts.lm_use_lsqnonlin && exist('lsqnonlin','file') == 2
        try
            lsqopts = optimoptions('lsqnonlin', ...
                'Display',           'off', ...
                'MaxIterations',     opts.lm_maxit, ...
                'FunctionTolerance', opts.lm_tol, ...
                'StepTolerance',     opts.lm_tol);
            [xsol, ~, res, exitflag] = lsqnonlin(fun, x0, [], [], lsqopts);
            info.method  = 'lsqnonlin';
            info.flag    = exitflag;
            info.resnorm = norm(res);
            return;
        catch
        end
    end

    if exist('fsolve','file') == 2
        try
            fsopts = optimoptions('fsolve', ...
                'Display',           'off', ...
                'MaxIterations',     opts.lm_maxit, ...
                'FunctionTolerance', opts.lm_tol, ...
                'StepTolerance',     opts.lm_tol);
            [xsol, fval, exitflag] = fsolve(fun, x0, fsopts);
            info.method  = 'fsolve';
            info.flag    = exitflag;
            info.resnorm = norm(fval);
            return;
        catch
        end
    end

    % Fallback: damped Newton with finite-difference Jacobian
    x = x0;
    for it = 1:opts.lm_maxit
        Fx = fun(x);
        if norm(Fx) < opts.lm_tol
            xsol         = x;
            info.method  = 'newton_fd';
            info.flag    = 1;
            info.resnorm = norm(Fx);
            return;
        end

        J  = fd_jacobian(fun, x);
        dx = -(J \ Fx);

        alpha    = 1.0;
        improved = false;
        for bt = 1:12
            x_try = x + alpha*dx;
            if norm(fun(x_try)) < norm(Fx)
                x        = x_try;
                improved = true;
                break;
            end
            alpha = alpha / 2;
        end

        if ~improved, break; end
    end

    xsol         = x;
    info.method  = 'newton_fd';
    info.flag    = -1;
    info.resnorm = norm(fun(x));
end

function [xupd, info] = accept_damped_delta_update(fun, x0, xsol, info, opts)
    F0 = fun(x0);
    n0 = norm(F0);
    if ~all(isfinite(xsol)) || ~isfinite(n0)
        xupd = x0;
        info.resnorm = n0;
        info.accepted_alpha = 0;
        info.accepted = false;
        return;
    end

    dx = xsol - x0;
    step_inf = max(abs(dx));
    if isfinite(opts.delta_step_cap) && opts.delta_step_cap > 0 && step_inf > opts.delta_step_cap
        dx = dx .* (opts.delta_step_cap / step_inf);
    end

    alpha = min(max(opts.delta_damping, 0), 1);
    if alpha == 0
        xupd = x0;
        info.resnorm = n0;
        info.accepted_alpha = 0;
        info.accepted = true;
        return;
    end

    best_x = x0;
    best_norm = n0;
    accepted = false;

    for bt = 1:opts.delta_backtrack_max
        x_try = x0 + alpha * dx;
        F_try = fun(x_try);
        n_try = norm(F_try);

        if all(isfinite(x_try)) && isfinite(n_try) && n_try <= max(n0, opts.lm_tol)
            best_x = x_try;
            best_norm = n_try;
            accepted = true;
            break;
        end

        alpha = 0.5 * alpha;
    end

    xupd = best_x;
    info.resnorm = best_norm;
    info.accepted_alpha = alpha * double(accepted);
    info.accepted = accepted;
end


function J = fd_jacobian(fun, x)
    fx = fun(x);
    n  = numel(x);
    m  = numel(fx);
    J  = zeros(m, n);
    h  = 1e-6;

    for i = 1:n
        xp = x;  xm = x;
        xp(i) = xp(i) + h;
        xm(i) = xm(i) - h;
        J(:,i) = (fun(xp) - fun(xm)) / (2*h);
    end
end

function y = cap_exp_arg(x)
    y = min(max(x, -700), 700);
end

function s = stable_tilted_payoff_sum(log_base, payoff, x)
    payoff_full = payoff + zeros(size(log_base));
    log_terms = log_base + x .* payoff_full;
    mask = isfinite(log_terms) & isfinite(payoff_full) & (payoff_full > 0);
    if ~any(mask(:))
        s = 0;
        return;
    end

    lt = log_terms(mask);
    pw = payoff_full(mask);
    m = max(lt);
    acc = sum(exp(lt - m) .* pw);
    if acc <= 0 || ~isfinite(acc)
        s = 0;
        return;
    end

    log_s = m + log(acc);
    if log_s >= log(realmax('double'))
        s = realmax('double');
    else
        s = exp(log_s);
    end
end

function y = logsumexp_all(x)
    x = x(isfinite(x));
    if isempty(x)
        y = -Inf;
        return;
    end
    m = max(x);
    y = m + log(sum(exp(x - m)));
end
