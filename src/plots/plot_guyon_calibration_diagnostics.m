function diag = plot_guyon_calibration_diagnostics(prior, theta, spx1, vix, spx2, opts, run_info)
% PLOT_GUYON_CALIBRATION_DIAGNOSTICS
%
% Diagnostics dashboard for the joint SPX/VIX calibration.
%
% It uses:
%   - the exact outputs of the marginal calibration functions
%   - the final joint state (prior + theta)
%
% and produces:
%   1) a 3x3 dashboard:
%       row 1: IV smiles (market / marginal fit / joint fit)
%       row 2: call prices (market / marginal fit / joint fit)
%       row 3: joint mass + conditional residual heatmaps
%   2) optionally, a convergence-history figure if run_info.history exists
%
% INPUTS
%   prior   : struct from build_guyon_prior_from_marginals
%   theta   : final theta (e.g. theta_star)
%
%   spx1 : struct with fields
%       .label
%       .Kmkt
%       .Vmarket_disc
%       .DF
%       .T
%       .S0
%       .q
%       .iv_mkt
%       .iv_fit
%       .C_fit_undisc
%
%   vix : struct with fields
%       .label
%       .Kmkt
%       .Vmarket_disc
%       .DF
%       .T
%       .F
%       .iv_mkt
%       .iv_fit
%       .C_fit_undisc
%
%   spx2 : same fields as spx1
%
%   opts : optional struct
%       .figDir = 'figures'
%       .figName = 'guyon_joint_diagnostics'
%       .historyName = 'guyon_joint_convergence'
%       .plotHistory = true
%       .visible = 'off'
%       .savePNG = true
%
%   run_info : optional, from run_guyon_joint_calibration
%
% OUTPUT
%   diag : struct with all computed diagnostics

    if nargin < 6, opts = struct(); end
    if nargin < 7, run_info = struct(); end

    if ~isfield(opts,'figDir'), opts.figDir = 'figures'; end
    if ~isfield(opts,'figName'), opts.figName = 'guyon_joint_diagnostics'; end
    if ~isfield(opts,'historyName'), opts.historyName = 'guyon_joint_convergence'; end
    if ~isfield(opts,'plotHistory'), opts.plotHistory = true; end
    if ~isfield(opts,'visible'), opts.visible = 'off'; end
    if ~isfield(opts,'savePNG'), opts.savePNG = true; end

    if ~exist(opts.figDir, 'dir')
        mkdir(opts.figDir);
    end

    
    % 1) Build the joint calibrated measure mu_star from prior + theta
    
    phi = guyon_phi_functions(prior, theta);
    mu_star = phi.weighted_mass;

    if any(~isfinite(mu_star(:))) || sum(mu_star(:)) <= 0
        error('Non-finite or non-positive joint mass from prior + theta.');
    end
    mu_star = mu_star / sum(mu_star(:));

    s1_grid = prior.s1_grid(:);
    v_grid  = prior.v_grid(:);
    s2_grid = prior.s2_grid;
    F12     = prior.F12;
    delta   = prior.delta;

    nS1 = numel(s1_grid);
    nV  = numel(v_grid);
    [nS1_, nV_, nZ] = size(s2_grid);

    if nS1_ ~= nS1 || nV_ ~= nV
        error('Dimension mismatch in prior grids.');
    end

    S1_3d = repmat(reshape(s1_grid, [nS1,1,1]), [1,nV,nZ]);
    V_3d  = repmat(reshape(v_grid,  [1,nV,1]),  [nS1,1,nZ]);

    % The calibration state uses decimal VIX levels, matching the joint
    % VIX targets used in the Sinkhorn step and the diagnostic strike axis.
    XVIX_3d = V_3d;

    ratio = s2_grid ./ max(F12 .* S1_3d, eps);
    Lratio = -(2 / delta) .* log(max(ratio, eps));

    
    % 2) Joint-implied prices/calls/IVs at the same strike sets as calibration
    
    % S1
    C1_joint = zeros(numel(spx1.Kmkt),1);
    for i = 1:numel(spx1.Kmkt)
        payoff = max(S1_3d - spx1.Kmkt(i), 0);
        tmp = mu_star .* payoff;
        C1_joint(i) = sum(tmp(:));
    end

    iv1_joint = nan(numel(spx1.Kmkt),1);
    r1 = -log(max(spx1.DF, eps)) / max(spx1.T, eps);
    for i = 1:numel(spx1.Kmkt)
        iv1_joint(i) = bs_iv_call_safe( ...
            spx1.S0, spx1.Kmkt(i), r1, spx1.q, spx1.T, spx1.DF * C1_joint(i));
    end

    % VIX calls, reconstructed from the decimal-VIX state.
    CV_joint = zeros(numel(vix.Kmkt),1);
    for i = 1:numel(vix.Kmkt)
        payoff = max(XVIX_3d - vix.Kmkt(i), 0);
        tmp = mu_star .* payoff;
        CV_joint(i) = sum(tmp(:));   % undiscounted Black-76 price
    end

    ivV_joint = nan(numel(vix.Kmkt),1);
    for i = 1:numel(vix.Kmkt)
        ivV_joint(i) = black76_iv_call_safe(vix.F, vix.Kmkt(i), vix.T, CV_joint(i));
    end

    % S2
    C2_joint = zeros(numel(spx2.Kmkt),1);
    for i = 1:numel(spx2.Kmkt)
        payoff = max(s2_grid - spx2.Kmkt(i), 0);
        tmp = mu_star .* payoff;
        C2_joint(i) = sum(tmp(:));
    end

    iv2_joint = nan(numel(spx2.Kmkt),1);
    r2 = -log(max(spx2.DF, eps)) / max(spx2.T, eps);
    for i = 1:numel(spx2.Kmkt)
        iv2_joint(i) = bs_iv_call_safe( ...
            spx2.S0, spx2.Kmkt(i), r2, spx2.q, spx2.T, spx2.DF * C2_joint(i));
    end

    % Market undiscounted calls from the same inputs used in marginal fitting
    if isfield(spx1, 'C_market_undisc') && ~isempty(spx1.C_market_undisc)
        C1_mkt = spx1.C_market_undisc(:);
    else
        C1_mkt = spx1.Vmarket_disc(:) ./ spx1.DF;
    end
    CV_mkt = vix.Vmarket_disc(:)  ./ vix.DF;
    if isfield(spx2, 'C_market_undisc') && ~isempty(spx2.C_market_undisc)
        C2_mkt = spx2.C_market_undisc(:);
    else
        C2_mkt = spx2.Vmarket_disc(:) ./ spx2.DF;
    end

    
    % 3) Conditional residuals of the joint model
    
    joint_s1v = sum(mu_star, 3);

    mean_s2_cond = nan(nS1, nV);
    mean_L_cond  = nan(nS1, nV);

    for j = 1:nS1
        for l = 1:nV
            m = joint_s1v(j,l);
            if m > 0
                w = squeeze(mu_star(j,l,:)) / m;
                s2_jl = squeeze(s2_grid(j,l,:));
                L_jl  = squeeze(Lratio(j,l,:));
                mean_s2_cond(j,l) = sum(w .* s2_jl);
                mean_L_cond(j,l)  = sum(w .* L_jl);
            end
        end
    end

    martingale_resid = mean_s2_cond - F12 * repmat(s1_grid, 1, nV);

    rhs_dispersion = repmat(v_grid(:)'.^2, nS1, 1);
    consistency_resid = mean_L_cond - rhs_dispersion;

    
    % 4) Basic scalar diagnostics
    
    diag = struct();

    diag.mu_star = mu_star;
    diag.joint_s1v = joint_s1v;

    diag.C1_joint = C1_joint;
    diag.CV_joint = CV_joint;
    diag.C2_joint = C2_joint;

    diag.iv1_joint = iv1_joint;
    diag.ivV_joint = ivV_joint;
    diag.iv2_joint = iv2_joint;

    diag.C1_mkt = C1_mkt;
    diag.CV_mkt = CV_mkt;
    diag.C2_mkt = C2_mkt;

    diag.errC1_joint = C1_joint - C1_mkt;
    diag.errCV_joint = CV_joint - CV_mkt;
    diag.errC2_joint = C2_joint - C2_mkt;

    diag.errC1_marg = spx1.C_fit_undisc(:) - C1_mkt;
    diag.errCV_marg = vix.C_fit_undisc(:)  - CV_mkt;
    diag.errC2_marg = spx2.C_fit_undisc(:) - C2_mkt;

    diag.mean_s2_cond = mean_s2_cond;
    diag.mean_L_cond  = mean_L_cond;
    diag.martingale_resid = martingale_resid;
    diag.consistency_resid = consistency_resid;

    diag.max_abs_C1_joint = max(abs(diag.errC1_joint));
    diag.max_abs_CV_joint = max(abs(diag.errCV_joint));
    diag.max_abs_C2_joint = max(abs(diag.errC2_joint));
    diag.max_abs_martingale = max(abs(martingale_resid(:)));
    diag.max_abs_consistency = max(abs(consistency_resid(:)));

    
    % 5) Main dashboard figure
    
    hfig = figure('Color','w', 'Position', [50 50 1700 1200], 'Visible', opts.visible);

    %  Row 1: IV smiles 
    subplot(3,3,1);
    plot(spx1.Kmkt, spx1.iv_fit(:)*100, '-k', 'LineWidth', 1.5); hold on;
    plot(spx1.Kmkt, spx1.iv_mkt(:)*100, 'go', 'MarkerFaceColor', [0 0.8 0]);
    plot(spx1.Kmkt, iv1_joint(:)*100, 'r--', 'LineWidth', 1.5);
    xline(spx1_forward_from_inputs(spx1), '--b', 'LineWidth', 1.0);
    xlabel('Strike'); ylabel('IV (%)');
    title(sprintf('%s smile', spx1.label));
    legend('Marginal fit','Market','Joint fit','Forward','Location','best');
    grid on; hold off;

    subplot(3,3,2);
    plot(vix.Kmkt, vix.iv_fit(:)*100, '-k', 'LineWidth', 1.5); hold on;
    plot(vix.Kmkt, vix.iv_mkt(:)*100, 'go', 'MarkerFaceColor', [0 0.8 0]);
    plot(vix.Kmkt, ivV_joint(:)*100, 'r--', 'LineWidth', 1.5);
    xline(vix.F, '--b', 'LineWidth', 1.0);
    xlabel('VIX strike'); ylabel('IV (%)');
    title(sprintf('%s smile', vix.label));
    legend('Marginal fit','Market','Joint fit','Future','Location','best');
    grid on; hold off;

    subplot(3,3,3);
    plot(spx2.Kmkt, spx2.iv_fit(:)*100, '-k', 'LineWidth', 1.5); hold on;
    plot(spx2.Kmkt, spx2.iv_mkt(:)*100, 'go', 'MarkerFaceColor', [0 0.8 0]);
    plot(spx2.Kmkt, iv2_joint(:)*100, 'r--', 'LineWidth', 1.5);
    xline(spx2_forward_from_inputs(spx2), '--b', 'LineWidth', 1.0);
    xlabel('Strike'); ylabel('IV (%)');
    title(sprintf('%s smile', spx2.label));
    legend('Marginal fit','Market','Joint fit','Forward','Location','best');
    grid on; hold off;

    %  Row 2: Call prices 
    subplot(3,3,4);
    plot(spx1.Kmkt, C1_mkt, 'go', 'MarkerFaceColor', [0 0.8 0]); hold on;
    plot(spx1.Kmkt, spx1.C_fit_undisc(:), '-k', 'LineWidth', 1.5);
    plot(spx1.Kmkt, C1_joint(:), 'r--', 'LineWidth', 1.5);
    xlabel('Strike'); ylabel('Undisc. call');
    title(sprintf('%s calls', spx1.label));
    legend('Market','Marginal fit','Joint fit','Location','best');
    grid on; hold off;

    subplot(3,3,5);
    plot(vix.Kmkt, CV_mkt, 'go', 'MarkerFaceColor', [0 0.8 0]); hold on;
    plot(vix.Kmkt, vix.C_fit_undisc(:), '-k', 'LineWidth', 1.5);
    plot(vix.Kmkt, CV_joint(:), 'r--', 'LineWidth', 1.5);
    xlabel('VIX strike'); ylabel('Undisc. call');
    title(sprintf('%s calls', vix.label));
    legend('Market','Marginal fit','Joint fit','Location','best');
    grid on; hold off;

    subplot(3,3,6);
    plot(spx2.Kmkt, C2_mkt, 'go', 'MarkerFaceColor', [0 0.8 0]); hold on;
    plot(spx2.Kmkt, spx2.C_fit_undisc(:), '-k', 'LineWidth', 1.5);
    plot(spx2.Kmkt, C2_joint(:), 'r--', 'LineWidth', 1.5);
    xlabel('Strike'); ylabel('Undisc. call');
    title(sprintf('%s calls', spx2.label));
    legend('Market','Marginal fit','Joint fit','Location','best');
    grid on; hold off;

    %  Row 3: joint model diagnostics 
    subplot(3,3,7);
    imagesc(v_grid, s1_grid, joint_s1v);
    axis xy; colorbar;
    xlabel('V = VIX/100'); ylabel('S1');
    title('Joint mass of (S1,V)');

    subplot(3,3,8);
    imagesc(v_grid, s1_grid, martingale_resid);
    axis xy; colorbar;
    xlabel('V = VIX/100'); ylabel('S1');
    title('Cond. mean residual: E[S2|S1,V] - F12 S1');

    subplot(3,3,9);
    imagesc(v_grid, s1_grid, consistency_resid);
    axis xy; colorbar;
    xlabel('V = VIX/100'); ylabel('S1');
    title('Cond. log residual: E[L|S1,V] - V^2');

    sgtitle(sprintf(['Guyon joint calibration diagnostics | ', ...
                     'max|C1|=%.2e  max|CV|=%.2e  max|C2|=%.2e  ', ...
                     'max|mart|=%.2e  max|cons|=%.2e'], ...
                     diag.max_abs_C1_joint, diag.max_abs_CV_joint, diag.max_abs_C2_joint, ...
                     diag.max_abs_martingale, diag.max_abs_consistency), ...
                     'FontSize', 14, 'FontWeight', 'bold');

    if opts.savePNG
        print(hfig, fullfile(opts.figDir, [opts.figName, '.png']), '-dpng', '-r300');
    end
    close(hfig);

    
    % 6) Optional convergence figure
    
    if opts.plotHistory && isstruct(run_info) && isfield(run_info, 'history') && ~isempty(run_info.history)
        H = run_info.history;

        hhist = figure('Color','w', 'Position', [80 80 1400 900], 'Visible', opts.visible);

        subplot(2,2,1);
        semilogy(H.iter, H.abs_F1, '-k', 'LineWidth', 1.5); hold on;
        semilogy(H.iter, H.abs_FV, '--r', 'LineWidth', 1.5);
        grid on;
        xlabel('Iteration'); ylabel('Absolute residual');
        title('Moment residuals');
        legend('|F1|','|FV|','Location','best');

        subplot(2,2,2);
        semilogy(H.iter, H.max_abs_C1, '-k', 'LineWidth', 1.5); hold on;
        semilogy(H.iter, H.max_abs_CV, '--r', 'LineWidth', 1.5);
        semilogy(H.iter, H.max_abs_C2, '-.b', 'LineWidth', 1.5);
        grid on;
        xlabel('Iteration'); ylabel('Max absolute residual');
        title('Call-price residuals');
        legend('|C1|','|CV|','|C2|','Location','best');

        subplot(2,2,3);
        semilogy(H.iter, H.max_abs_DS, '-k', 'LineWidth', 1.5); hold on;
        semilogy(H.iter, H.max_abs_DL, '--r', 'LineWidth', 1.5);
        grid on;
        xlabel('Iteration'); ylabel('Max absolute residual');
        title('Conditional residuals');
        legend('|PhiDeltaS|','|PhiDeltaL|','Location','best');

        subplot(2,2,4);
        semilogy(H.iter, H.theta_step_inf, '-k', 'LineWidth', 1.5); hold on;
        semilogy(H.iter, max(H.delta_flag_bad_frac, 1e-12), '--r', 'LineWidth', 1.5);
        grid on;
        xlabel('Iteration'); ylabel('Scale');
        title('Step size and failed Delta solves');
        legend('||\Delta\theta||_\infty','bad Delta solve frac','Location','best');

        sgtitle('Guyon joint calibration convergence history', 'FontSize', 14, 'FontWeight', 'bold');

        if opts.savePNG
            print(hhist, fullfile(opts.figDir, [opts.historyName, '.png']), '-dpng', '-r300');
        end
        close(hhist);
    end
end

% Auxiliary Functions

function F = spx1_forward_from_inputs(spx)
    r = -log(max(spx.DF, eps)) / max(spx.T, eps);
    F = spx.S0 * exp((r - spx.q) * spx.T);
end

function F = spx2_forward_from_inputs(spx)
    r = -log(max(spx.DF, eps)) / max(spx.T, eps);
    F = spx.S0 * exp((r - spx.q) * spx.T);
end

function sigma = bs_iv_call_safe(S0, K, r, q, T, Cdisc)
    try
        sigma = bs_iv_call_local(S0, K, r, q, T, Cdisc);
    catch
        sigma = NaN;
    end
end

function sigma = black76_iv_call_safe(F, K, T, C)
    try
        sigma = black76_iv_call_local(F, K, T, C);
    catch
        sigma = NaN;
    end
end

function sigma = bs_iv_call_local(S0, K, r, q, T, Cdisc)
    if Cdisc <= 0 || ~isfinite(Cdisc), sigma = NaN; return; end
    DF = exp(-r*T);
    intrinsic = max(S0*exp(-q*T) - K*DF, 0);
    if Cdisc <= intrinsic + 1e-14
        sigma = 1e-12;
        return;
    end
    f = @(s) bs_price_local(S0, K, r, q, T, s) - Cdisc;
    a = 1e-12; b = 5; fa = f(a); fb = f(b);
    if ~isfinite(fa) || ~isfinite(fb)
        sigma = NaN; return;
    end
    if fa*fb > 0
        b = 50; fb = f(b);
        if fa*fb > 0 || ~isfinite(fb)
            sigma = NaN; return;
        end
    end
    for it = 1:80
        c = 0.5*(a+b); fc = f(c);
        if ~isfinite(fc)
            sigma = NaN; return;
        end
        if abs(fc) < 1e-10
            sigma = c; return;
        end
        if fa*fc <= 0
            b = c; fb = fc;
        else
            a = c; fa = fc;
        end
    end
    sigma = 0.5*(a+b);
end

function price = bs_price_local(S0, K, r, q, T, sigma)
    if sigma <= 0
        price = max(S0*exp(-q*T) - K*exp(-r*T), 0);
        return;
    end
    vol = sigma * sqrt(max(T, 1e-20));
    d1 = (log(S0./K) + (r - q + 0.5*vol.^2)) ./ vol;
    d2 = d1 - vol;
    Nd1 = 0.5*(1 + erf(d1/sqrt(2)));
    Nd2 = 0.5*(1 + erf(d2/sqrt(2)));
    price = S0*exp(-q*T).*Nd1 - K*exp(-r*T).*Nd2;
end

function iv = black76_iv_call_local(F, K, T, C)
    if C <= 0 || ~isfinite(C), iv = NaN; return; end
    intrinsic = max(F - K, 0);
    if C <= intrinsic + 1e-14
        iv = 1e-12;
        return;
    end
    f = @(sigma) black76_price_local(F, K, T, sigma) - C;
    a = 1e-12; b = 5; fa = f(a); fb = f(b);
    if ~isfinite(fa) || ~isfinite(fb)
        iv = NaN; return;
    end
    if fa*fb > 0
        b = 50; fb = f(b);
        if fa*fb > 0 || ~isfinite(fb)
            iv = NaN; return;
        end
    end
    for it = 1:80
        c = 0.5*(a+b); fc = f(c);
        if ~isfinite(fc)
            iv = NaN; return;
        end
        if abs(fc) < 1e-10
            iv = c; return;
        end
        if fa*fc <= 0
            b = c; fb = fc;
        else
            a = c; fa = fc;
        end
    end
    iv = 0.5*(a+b);
end

function price = black76_price_local(F, K, T, sigma)
    if sigma <= 0
        price = max(F - K, 0);
        return;
    end
    vol = sigma * sqrt(max(T, 1e-20));
    d1 = (log(F./K) + 0.5*vol.^2) ./ vol;
    d2 = d1 - vol;
    Nd1 = 0.5*(1 + erf(d1/sqrt(2)));
    Nd2 = 0.5*(1 + erf(d2/sqrt(2)));
    price = F .* Nd1 - K .* Nd2;
end
