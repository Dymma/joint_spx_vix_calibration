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
%       .residualName = 'guyon_joint_price_residuals'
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
    if ~isfield(opts,'residualName'), opts.residualName = 'guyon_joint_price_residuals'; end
    if ~isfield(opts,'plotHistory'), opts.plotHistory = true; end
    if ~isfield(opts,'visible'), opts.visible = 'off'; end
    if ~isfield(opts,'savePNG'), opts.savePNG = true; end
    if ~isfield(opts,'activeMassRelTol'), opts.activeMassRelTol = 1e-6; end
    % Optional x-axis zoom on the smile (row 1) + price (row 2) panels, e.g. to
    % Guyon's published strike window. Default [] = no zoom (unchanged behaviour).
    if ~isfield(opts,'xlim_spx1'), opts.xlim_spx1 = []; end
    if ~isfield(opts,'xlim_vix'),  opts.xlim_vix  = []; end
    if ~isfield(opts,'xlim_spx2'), opts.xlim_spx2 = []; end

    if ~exist(opts.figDir, 'dir')
        mkdir(opts.figDir);
    end

    
    % 1) Build the joint calibrated measure mu_star from prior + theta
    
    phi = guyon_phi_functions(prior, theta);
    mu_star = phi.weighted_mass;

    if any(~isfinite(mu_star(:))) || sum(mu_star(:)) <= 0
        error('Non-finite or non-positive joint mass from prior + theta.');
    end
    total_mass = sum(mu_star(:));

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
    P1_joint = zeros(numel(spx1.Kmkt),1);
    for i = 1:numel(spx1.Kmkt)
        K = spx1.Kmkt(i);
        call_payoff = max(S1_3d - K, 0);
        put_payoff  = max(K - S1_3d, 0);
        C1_joint(i) = sum(mu_star(:) .* call_payoff(:));
        P1_joint(i) = sum(mu_star(:) .* put_payoff(:));
    end

    F1_eff = sum(mu_star(:) .* S1_3d(:));
    iv1_joint = nan(numel(spx1.Kmkt),1);
    s1_lo = min(s1_grid); s1_hi = max(s1_grid);
    for i = 1:numel(spx1.Kmkt)
        K = spx1.Kmkt(i);
        if K < s1_lo || K > s1_hi
            continue;
        end
        iv1_joint(i) = black76_iv_otm_direct_safe(F1_eff, K, spx1.T, C1_joint(i), P1_joint(i));
    end

    % VIX calls, reconstructed from the decimal-VIX state.
    CV_joint = zeros(numel(vix.Kmkt),1);
    for i = 1:numel(vix.Kmkt)
        payoff = max(XVIX_3d - vix.Kmkt(i), 0);
        tmp = mu_star .* payoff;
        CV_joint(i) = sum(tmp(:));   % undiscounted Black-76 price
    end

    FV_eff = sum(mu_star(:) .* XVIX_3d(:));
    ivV_joint = nan(numel(vix.Kmkt),1);
    for i = 1:numel(vix.Kmkt)
        ivV_joint(i) = black76_iv_call_safe(FV_eff, vix.Kmkt(i), vix.T, CV_joint(i));
    end

    % S2
    C2_joint = zeros(numel(spx2.Kmkt),1);
    P2_joint = zeros(numel(spx2.Kmkt),1);
    for i = 1:numel(spx2.Kmkt)
        K = spx2.Kmkt(i);
        call_payoff = max(s2_grid - K, 0);
        put_payoff  = max(K - s2_grid, 0);
        C2_joint(i) = sum(mu_star(:) .* call_payoff(:));
        P2_joint(i) = sum(mu_star(:) .* put_payoff(:));
    end

    F2_eff = sum(mu_star(:) .* s2_grid(:));
    iv2_joint = nan(numel(spx2.Kmkt),1);
    s2_lo = min(s2_grid(:)); s2_hi = max(s2_grid(:));
    for i = 1:numel(spx2.Kmkt)
        K = spx2.Kmkt(i);
        if K < s2_lo || K > s2_hi
            continue;
        end
        iv2_joint(i) = black76_iv_otm_direct_safe(F2_eff, K, spx2.T, C2_joint(i), P2_joint(i));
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
    
    [K1_target, C1_target, Type1_target] = target_curve_from_struct(spx1, spx1.Kmkt, C1_mkt, repmat({'c'}, numel(C1_mkt), 1));
    [KV_target, CV_target, TypeV_target] = target_curve_from_struct(vix,  vix.Kmkt,  CV_mkt, repmat({'c'}, numel(CV_mkt), 1));
    [K2_target, C2_target, Type2_target] = target_curve_from_struct(spx2, spx2.Kmkt, C2_mkt, repmat({'c'}, numel(C2_mkt), 1));

    C1_joint_target = joint_option_values(mu_star, S1_3d, K1_target, Type1_target);
    CV_joint_target = joint_option_values(mu_star, XVIX_3d, KV_target, TypeV_target);
    C2_joint_target = joint_option_values(mu_star, s2_grid, K2_target, Type2_target);

    C1_marg_target = marginal_option_values_from_calls(spx1.Kmkt, spx1.C_fit_undisc(:), spx1_forward_from_inputs(spx1), K1_target, Type1_target);
    CV_marg_target = interp_by_strike(vix.Kmkt,  vix.C_fit_undisc(:),  KV_target);
    C2_marg_target = marginal_option_values_from_calls(spx2.Kmkt, spx2.C_fit_undisc(:), spx2_forward_from_inputs(spx2), K2_target, Type2_target);

    C1_target_call_equiv = option_values_to_calls(K1_target, C1_target, Type1_target, spx1_forward_from_inputs(spx1));
    C2_target_call_equiv = option_values_to_calls(K2_target, C2_target, Type2_target, spx2_forward_from_inputs(spx2));

    ivV_target = nan(numel(KV_target), 1);
    ivV_joint_target = nan(numel(KV_target), 1);
    for i = 1:numel(KV_target)
        ivV_target(i) = black76_iv_call_safe(vix.F, KV_target(i), vix.T, CV_target(i));
        ivV_joint_target(i) = black76_iv_call_safe(FV_eff, KV_target(i), vix.T, CV_joint_target(i));
    end

    joint_s1v = sum(mu_star, 3);
    active_mass_threshold = opts.activeMassRelTol * max(joint_s1v(:));
    active_s1v_mask = joint_s1v >= active_mass_threshold;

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
    martingale_resid_active = martingale_resid;
    consistency_resid_active = consistency_resid;
    martingale_resid_active(~active_s1v_mask) = NaN;
    consistency_resid_active(~active_s1v_mask) = NaN;

    
    % 4) Basic scalar diagnostics
    
    diag = struct();

    diag.mu_star = mu_star;
    diag.total_mass = total_mass;
    diag.mass_residual = total_mass - 1;
    diag.F1_eff = F1_eff;
    diag.F2_eff = F2_eff;
    diag.FV_eff = FV_eff;
    diag.joint_s1v = joint_s1v;
    diag.active_s1v_mask = active_s1v_mask;
    diag.active_mass_threshold = active_mass_threshold;
    diag.iv_method = 'direct OTM payoff inversion from the calibrated joint measure';

    diag.C1_joint = C1_joint;
    diag.P1_joint = P1_joint;
    diag.CV_joint = CV_joint;
    diag.C2_joint = C2_joint;
    diag.P2_joint = P2_joint;

    diag.C1_joint_target = C1_joint_target;
    diag.CV_joint_target = CV_joint_target;
    diag.C2_joint_target = C2_joint_target;

    diag.iv1_joint = iv1_joint;
    diag.ivV_joint = ivV_joint;
    diag.iv2_joint = iv2_joint;
    diag.ivV_target = ivV_target;
    diag.ivV_joint_target = ivV_joint_target;

    diag.C1_mkt = C1_mkt;
    diag.CV_mkt = CV_mkt;
    diag.C2_mkt = C2_mkt;

    diag.K1_target = K1_target;
    diag.KV_target = KV_target;
    diag.K2_target = K2_target;
    diag.C1_target = C1_target;
    diag.CV_target = CV_target;
    diag.C2_target = C2_target;
    diag.Type1_target = Type1_target;
    diag.TypeV_target = TypeV_target;
    diag.Type2_target = Type2_target;

    diag.errC1_market = C1_joint - C1_mkt;
    diag.errCV_market = CV_joint - CV_mkt;
    diag.errC2_market = C2_joint - C2_mkt;

    diag.errC1_target = C1_joint_target - C1_target;
    diag.errCV_target = CV_joint_target - CV_target;
    diag.errC2_target = C2_joint_target - C2_target;

    diag.errC1_marg_market = spx1.C_fit_undisc(:) - C1_mkt;
    diag.errCV_marg_market = vix.C_fit_undisc(:)  - CV_mkt;
    diag.errC2_marg_market = spx2.C_fit_undisc(:) - C2_mkt;

    diag.errC1_marg_target = C1_marg_target - C1_target;
    diag.errCV_marg_target = CV_marg_target - CV_target;
    diag.errC2_marg_target = C2_marg_target - C2_target;

    % Backward-compatible names now mean errors against actual Sinkhorn
    % targets, not necessarily raw market quotes.
    diag.errC1_joint = diag.errC1_target;
    diag.errCV_joint = diag.errCV_target;
    diag.errC2_joint = diag.errC2_target;
    diag.errC1_marg = diag.errC1_marg_target;
    diag.errCV_marg = diag.errCV_marg_target;
    diag.errC2_marg = diag.errC2_marg_target;

    diag.mean_s2_cond = mean_s2_cond;
    diag.mean_L_cond  = mean_L_cond;
    diag.martingale_resid = martingale_resid;
    diag.consistency_resid = consistency_resid;
    diag.martingale_resid_active = martingale_resid_active;
    diag.consistency_resid_active = consistency_resid_active;

    diag.max_abs_C1_joint = max_abs_finite(diag.errC1_target);
    diag.max_abs_CV_joint = max_abs_finite(diag.errCV_target);
    diag.max_abs_C2_joint = max_abs_finite(diag.errC2_target);
    diag.max_abs_C1_market = max_abs_finite(diag.errC1_market);
    diag.max_abs_CV_market = max_abs_finite(diag.errCV_market);
    diag.max_abs_C2_market = max_abs_finite(diag.errC2_market);
    diag.max_abs_martingale_raw = max_abs_finite(martingale_resid);
    diag.max_abs_consistency_raw = max_abs_finite(consistency_resid);
    diag.max_abs_martingale = max_abs_finite(martingale_resid_active);
    diag.max_abs_consistency = max_abs_finite(consistency_resid_active);
    diag.mw_mean_abs_martingale = mass_weighted_mean_abs(martingale_resid, joint_s1v);
    diag.mw_mean_abs_consistency = mass_weighted_mean_abs(consistency_resid, joint_s1v);
    diag.mw_rms_martingale = mass_weighted_rms(martingale_resid, joint_s1v);
    diag.mw_rms_consistency = mass_weighted_rms(consistency_resid, joint_s1v);
    diag.mw_p99_abs_martingale = mass_weighted_abs_quantile(martingale_resid, joint_s1v, 0.99);
    diag.mw_p99_abs_consistency = mass_weighted_abs_quantile(consistency_resid, joint_s1v, 0.99);
    diag.residual_alignment = residual_alignment_check(diag, run_info);

    
    % 5) Main dashboard figure
    
    hfig = figure('Color','w', 'Position', [50 50 1700 1200], 'Visible', opts.visible);

    %  Row 1: IV smiles 
    subplot(3,3,1);
    mask1_iv = isfinite(iv1_joint(:));
    plot_sorted_xy(spx1.Kmkt(mask1_iv), spx1.iv_fit(mask1_iv)*100, '-k', 'LineWidth', 1.5); hold on;
    plot_sorted_xy(spx1.Kmkt(mask1_iv), spx1.iv_mkt(mask1_iv)*100, 'go', 'MarkerFaceColor', [0 0.8 0]);
    plot_sorted_xy(spx1.Kmkt(mask1_iv), iv1_joint(mask1_iv)*100, 'r--', 'LineWidth', 1.5);
    xline(spx1_forward_from_inputs(spx1), '--b', 'LineWidth', 1.0);
    xlabel('Strike'); ylabel('IV (%)');
    title(sprintf('%s OTM implied vols (direct joint payoff)', spx1.label));
    legend('Marginal fit','Market','Joint fit','Forward','Location','best');
    grid on; hold off;

    subplot(3,3,2);
    plot_sorted_xy(vix.Kmkt, vix.iv_fit(:)*100, '-k', 'LineWidth', 1.5); hold on;
    plot_sorted_xy(vix.Kmkt, vix.iv_mkt(:)*100, 'go', 'MarkerFaceColor', [0 0.8 0]);
    plot_sorted_xy(vix.Kmkt, ivV_joint(:)*100, 'r--', 'LineWidth', 1.5);
    plot_sorted_xy(KV_target, ivV_target(:)*100, 'ms', 'MarkerSize', 5);
    xline(vix.F, '--b', 'LineWidth', 1.0);
    xlabel('VIX strike'); ylabel('IV (%)');
    title(sprintf('%s call implied vols (target-aware)', vix.label));
    legend('Raw marginal fit','Raw market','Joint fit','Calibration target','Future','Location','best');
    grid on; hold off;

    subplot(3,3,3);
    mask2_iv = isfinite(iv2_joint(:));
    plot_sorted_xy(spx2.Kmkt(mask2_iv), spx2.iv_fit(mask2_iv)*100, '-k', 'LineWidth', 1.5); hold on;
    plot_sorted_xy(spx2.Kmkt(mask2_iv), spx2.iv_mkt(mask2_iv)*100, 'go', 'MarkerFaceColor', [0 0.8 0]);
    plot_sorted_xy(spx2.Kmkt(mask2_iv), iv2_joint(mask2_iv)*100, 'r--', 'LineWidth', 1.5);
    xline(spx2_forward_from_inputs(spx2), '--b', 'LineWidth', 1.0);
    xlabel('Strike'); ylabel('IV (%)');
    title(sprintf('%s OTM implied vols (direct joint payoff)', spx2.label));
    legend('Marginal fit','Market','Joint fit','Forward','Location','best');
    grid on; hold off;

    %  Row 2: Call prices 
    subplot(3,3,4);
    plot_sorted_xy(spx1.Kmkt, C1_mkt, 'go', 'MarkerFaceColor', [0 0.8 0]); hold on;
    plot_sorted_xy(spx1.Kmkt, spx1.C_fit_undisc(:), '-k', 'LineWidth', 1.5);
    plot_sorted_xy(spx1.Kmkt, C1_joint(:), 'r--', 'LineWidth', 1.5);
    plot_sorted_xy(K1_target, C1_target_call_equiv, 'ms', 'MarkerSize', 5);
    xlabel('Strike'); ylabel('Undisc. call');
    title(sprintf('%s call prices (market reference + target-equivalent)', spx1.label));
    legend('Market','Marginal fit','Joint fit','Calibration target equiv.','Location','best');
    grid on; hold off;

    subplot(3,3,5);
    plot_sorted_xy(vix.Kmkt, CV_mkt, 'go', 'MarkerFaceColor', [0 0.8 0]); hold on;
    plot_sorted_xy(vix.Kmkt, vix.C_fit_undisc(:), '-k', 'LineWidth', 1.5);
    plot_sorted_xy(vix.Kmkt, CV_joint(:), 'r--', 'LineWidth', 1.5);
    plot_sorted_xy(KV_target, CV_target, 'ms', 'MarkerSize', 5);
    xlabel('VIX strike'); ylabel('Undisc. call');
    title(sprintf('%s call prices (market reference + target)', vix.label));
    legend('Market','Marginal fit','Joint fit','Calibration target','Location','best');
    grid on; hold off;

    subplot(3,3,6);
    plot_sorted_xy(spx2.Kmkt, C2_mkt, 'go', 'MarkerFaceColor', [0 0.8 0]); hold on;
    plot_sorted_xy(spx2.Kmkt, spx2.C_fit_undisc(:), '-k', 'LineWidth', 1.5);
    plot_sorted_xy(spx2.Kmkt, C2_joint(:), 'r--', 'LineWidth', 1.5);
    plot_sorted_xy(K2_target, C2_target_call_equiv, 'ms', 'MarkerSize', 5);
    xlabel('Strike'); ylabel('Undisc. call');
    title(sprintf('%s call prices (market reference + target-equivalent)', spx2.label));
    legend('Market','Marginal fit','Joint fit','Calibration target equiv.','Location','best');
    grid on; hold off;

    %  Row 3: joint model diagnostics 
    subplot(3,3,7);
    imagesc(v_grid, s1_grid, joint_s1v);
    axis xy; colorbar;
    xlabel('V = VIX/100'); ylabel('S1');
    title('Joint mass of (S1,V)');

    subplot(3,3,8);
    imagesc(v_grid, s1_grid, martingale_resid_active);
    axis xy; colorbar;
    xlabel('V = VIX/100'); ylabel('S1');
    title(sprintf('Active cond. mean residual (mass >= %.0e max)', opts.activeMassRelTol));

    subplot(3,3,9);
    imagesc(v_grid, s1_grid, consistency_resid_active);
    axis xy; colorbar;
    xlabel('V = VIX/100'); ylabel('S1');
    title(sprintf('Active cond. log residual (mass >= %.0e max)', opts.activeMassRelTol));

    sgtitle(sprintf(['Guyon joint calibration diagnostics | ', ...
                     'actual Sinkhorn measure; IVs are derived diagnostics | ', ...
                     'mass-1=%.2e  ', ...
                     'max|C1|=%.2e  max|CV|=%.2e  max|C2|=%.2e  ', ...
                     'activeMax(mart)=%.2e  activeMax(cons)=%.2e'], ...
                     diag.mass_residual, ...
                     diag.max_abs_C1_joint, diag.max_abs_CV_joint, diag.max_abs_C2_joint, ...
                     diag.max_abs_martingale, diag.max_abs_consistency), ...
                     'FontSize', 14, 'FontWeight', 'bold');

    % Optional zoom of the smile + price rows to a strike window (refit y too).
    if ~isempty(opts.xlim_spx1), zoom_axis_to_x(3,3,1, opts.xlim_spx1); zoom_axis_to_x(3,3,4, opts.xlim_spx1); end
    if ~isempty(opts.xlim_vix),  zoom_axis_to_x(3,3,2, opts.xlim_vix);  zoom_axis_to_x(3,3,5, opts.xlim_vix);  end
    if ~isempty(opts.xlim_spx2), zoom_axis_to_x(3,3,3, opts.xlim_spx2); zoom_axis_to_x(3,3,6, opts.xlim_spx2); end

    if opts.savePNG
        print(hfig, fullfile(opts.figDir, [opts.figName, '.png']), '-dpng', '-r300');
    end
    close(hfig);

    % 6) Per-strike option-target residual report

    hres = figure('Color','w', 'Position', [90 90 1600 900], 'Visible', opts.visible);

    subplot(2,3,1);
    plot_sorted_xy(K1_target, diag.errC1_target, 'r--', 'LineWidth', 1.5); hold on;
    plot_sorted_xy(K1_target, diag.errC1_marg_target, '-k', 'LineWidth', 1.2);
    yline(0, ':b');
    xlabel('Strike'); ylabel('Abs. error');
    title(sprintf('%s abs option-target error', spx1.label));
    legend('Joint - target', 'Marginal - target', 'Zero', 'Location', 'best');
    grid on; hold off;

    subplot(2,3,2);
    plot_sorted_xy(KV_target, diag.errCV_target, 'r--', 'LineWidth', 1.5); hold on;
    plot_sorted_xy(KV_target, diag.errCV_marg_target, '-k', 'LineWidth', 1.2);
    yline(0, ':b');
    xlabel('VIX strike'); ylabel('Abs. error');
    title(sprintf('%s abs target error', vix.label));
    legend('Joint - target', 'Marginal - target', 'Zero', 'Location', 'best');
    grid on; hold off;

    subplot(2,3,3);
    plot_sorted_xy(K2_target, diag.errC2_target, 'r--', 'LineWidth', 1.5); hold on;
    plot_sorted_xy(K2_target, diag.errC2_marg_target, '-k', 'LineWidth', 1.2);
    yline(0, ':b');
    xlabel('Strike'); ylabel('Abs. error');
    title(sprintf('%s abs option-target error', spx2.label));
    legend('Joint - target', 'Marginal - target', 'Zero', 'Location', 'best');
    grid on; hold off;

    subplot(2,3,4);
    plot_sorted_xy(K1_target, safe_rel_error(diag.errC1_target, C1_target), 'r--', 'LineWidth', 1.5); hold on;
    plot_sorted_xy(K1_target, safe_rel_error(diag.errC1_marg_target, C1_target), '-k', 'LineWidth', 1.2);
    yline(0, ':b');
    xlabel('Strike'); ylabel('Rel. error');
    title(sprintf('%s rel option-target error', spx1.label));
    legend('Joint / target', 'Marginal / target', 'Zero', 'Location', 'best');
    grid on; hold off;

    subplot(2,3,5);
    plot_sorted_xy(KV_target, safe_rel_error(diag.errCV_target, CV_target), 'r--', 'LineWidth', 1.5); hold on;
    plot_sorted_xy(KV_target, safe_rel_error(diag.errCV_marg_target, CV_target), '-k', 'LineWidth', 1.2);
    yline(0, ':b');
    xlabel('VIX strike'); ylabel('Rel. error');
    title(sprintf('%s rel target error', vix.label));
    legend('Joint / target', 'Marginal / target', 'Zero', 'Location', 'best');
    grid on; hold off;

    subplot(2,3,6);
    plot_sorted_xy(K2_target, safe_rel_error(diag.errC2_target, C2_target), 'r--', 'LineWidth', 1.5); hold on;
    plot_sorted_xy(K2_target, safe_rel_error(diag.errC2_marg_target, C2_target), '-k', 'LineWidth', 1.2);
    yline(0, ':b');
    xlabel('Strike'); ylabel('Rel. error');
    title(sprintf('%s rel option-target error', spx2.label));
    legend('Joint / target', 'Marginal / target', 'Zero', 'Location', 'best');
    grid on; hold off;

    sgtitle('Guyon joint calibration residuals against actual Sinkhorn option targets', 'FontSize', 14, 'FontWeight', 'bold');

    if opts.savePNG
        print(hres, fullfile(opts.figDir, [opts.residualName, '.png']), '-dpng', '-r300');
    end
    close(hres);

    
    % 7) Optional convergence figure
    
    if opts.plotHistory && isstruct(run_info) && isfield(run_info, 'history') && ~isempty(run_info.history)
        H = run_info.history;

        hhist = figure('Color','w', 'Position', [80 80 1400 900], 'Visible', opts.visible);

        subplot(2,2,1);
        if isfield(H, 'abs_mass')
            semilogy(H.iter, H.abs_mass, ':b', 'LineWidth', 1.5); hold on;
        else
            hold on;
        end
        semilogy(H.iter, H.abs_F1, '-k', 'LineWidth', 1.5);
        semilogy(H.iter, H.abs_FV, '--r', 'LineWidth', 1.5);
        grid on;
        xlabel('Iteration'); ylabel('Absolute residual');
        title('Moment residuals');
        if isfield(H, 'abs_mass')
            legend('|mass-1|','|F1|','|FV|','Location','best');
        else
            legend('|F1|','|FV|','Location','best');
        end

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
        title('Sinkhorn Delta residuals');
        legend('|PhiDeltaS|','|PhiDeltaL|','Location','best');

        subplot(2,2,4);
        semilogy(H.iter, H.theta_step_inf, '-k', 'LineWidth', 1.5); hold on;
        legend_labels = {'||\Delta\theta||_\infty'};
        if isfield(H, 'step_a1')
            semilogy(H.iter, max(H.step_a1, 1e-16), '-', 'Color', [0.20 0.55 0.90], 'LineWidth', 1.0);
            semilogy(H.iter, max(H.step_aV, 1e-16), '-', 'Color', [0.10 0.65 0.25], 'LineWidth', 1.0);
            semilogy(H.iter, max(H.step_a2, 1e-16), '-', 'Color', [0.85 0.35 0.10], 'LineWidth', 1.0);
            semilogy(H.iter, max(H.step_DeltaS, 1e-16), ':', 'Color', [0.15 0.15 0.15], 'LineWidth', 1.2);
            semilogy(H.iter, max(H.step_DeltaL, 1e-16), ':', 'Color', [0.65 0.15 0.15], 'LineWidth', 1.2);
            legend_labels = [legend_labels, {'a1 step','aV step','a2 step','DeltaS step','DeltaL step'}]; %#ok<AGROW>
        end
        semilogy(H.iter, max(H.delta_flag_bad_frac, 1e-12), '--r', 'LineWidth', 1.5);
        legend_labels = [legend_labels, {'bad Delta solve frac'}];
        grid on;
        xlabel('Iteration'); ylabel('Scale');
        title('Step size by multiplier block');
        legend(legend_labels, 'Location','best');

        sgtitle('Guyon joint calibration convergence history', 'FontSize', 14, 'FontWeight', 'bold');

        if opts.savePNG
            print(hhist, fullfile(opts.figDir, [opts.historyName, '.png']), '-dpng', '-r300');
        end
        close(hhist);
    end
end

% Auxiliary Functions

function V = joint_option_values(mu_star, state_grid, K, types)
    K = K(:);
    types = normalize_option_types(types, numel(K));
    V = zeros(numel(K), 1);
    for i = 1:numel(K)
        if strcmpi(types{i}, 'p')
            payoff = max(K(i) - state_grid, 0);
        else
            payoff = max(state_grid - K(i), 0);
        end
        V(i) = sum(mu_star(:) .* payoff(:));
    end
end

function [K_target, C_target, Type_target] = target_curve_from_struct(obj, K_fallback, C_fallback, Type_fallback)
    if isfield(obj, 'K_target') && isfield(obj, 'C_target_undisc') && ...
            ~isempty(obj.K_target) && ~isempty(obj.C_target_undisc)
        K_target = obj.K_target(:);
        C_target = obj.C_target_undisc(:);
        if isfield(obj, 'Type_target') && ~isempty(obj.Type_target)
            Type_target = normalize_option_types(obj.Type_target, numel(K_target));
        else
            Type_target = repmat({'c'}, numel(K_target), 1);
        end
    else
        K_target = K_fallback(:);
        C_target = C_fallback(:);
        Type_target = normalize_option_types(Type_fallback, numel(K_target));
    end

    valid = isfinite(K_target) & isfinite(C_target);
    K_target = K_target(valid);
    C_target = C_target(valid);
    Type_target = Type_target(valid);
    [K_target, idx] = sort(K_target);
    C_target = C_target(idx);
    Type_target = Type_target(idx);
end

function yq = interp_by_strike(K, y, Kq)
    K = K(:);
    y = y(:);
    Kq = Kq(:);
    valid = isfinite(K) & isfinite(y);
    K = K(valid);
    y = y(valid);
    [K, idx] = sort(K);
    y = y(idx);
    [K, ia] = unique(K, 'stable');
    y = y(ia);
    if numel(K) < 2
        yq = nan(size(Kq));
        return;
    end
    yq = interp1(K, y, Kq, 'linear', NaN);
end

function Vq = marginal_option_values_from_calls(K_src, C_src, F, Kq, types)
    Cq = interp_by_strike(K_src, C_src, Kq);
    Vq = option_values_from_calls(Kq, Cq, types, F);
end

function C = option_values_to_calls(K, V, types, F)
    K = K(:);
    V = V(:);
    types = normalize_option_types(types, numel(K));
    C = V;
    is_put = strcmp(types, 'p');
    C(is_put) = V(is_put) + (F - K(is_put));
end

function V = option_values_from_calls(K, C, types, F)
    K = K(:);
    C = C(:);
    types = normalize_option_types(types, numel(K));
    V = C;
    is_put = strcmp(types, 'p');
    V(is_put) = C(is_put) - (F - K(is_put));
end

function types = normalize_option_types(types, n)
    if n == 0
        types = cell(0, 1);
        return;
    end
    types = cellstr(lower(strtrim(string(types(:)))));
    if numel(types) == 1 && n > 1
        types = repmat(types, n, 1);
    end
    if numel(types) ~= n
        error('Option-type vector must have length %d.', n);
    end
    if any(~ismember(types, {'c', 'p'}))
        error('Option-type vector must contain only ''c'' or ''p''.');
    end
end

function F = spx1_forward_from_inputs(spx)
    if isfield(spx, 'F') && isscalar(spx.F) && isfinite(spx.F) && spx.F > 0
        F = spx.F;
    else
        r = -log(max(spx.DF, eps)) / max(spx.T, eps);
        F = spx.S0 * exp((r - spx.q) * spx.T);
    end
end

function h = plot_sorted_xy(x, y, varargin)
    x = x(:);
    y = y(:);
    valid = isfinite(x) & isfinite(y);
    x = x(valid);
    y = y(valid);
    [x, idx] = sort(x);
    y = y(idx);
    h = plot(x, y, varargin{:});
end

function F = spx2_forward_from_inputs(spx)
    if isfield(spx, 'F') && isscalar(spx.F) && isfinite(spx.F) && spx.F > 0
        F = spx.F;
    else
        r = -log(max(spx.DF, eps)) / max(spx.T, eps);
        F = spx.S0 * exp((r - spx.q) * spx.T);
    end
end

function zoom_axis_to_x(nr, nc, idx, win)
%ZOOM_AXIS_TO_X  Set xlim on subplot(nr,nc,idx) to win and refit ylim to the
%   data visible inside that window (ignores xline/ConstantLine objects).
    ax = subplot(nr, nc, idx);
    xlim(ax, win);
    ylo = inf; yhi = -inf;
    ch = get(ax, 'Children');
    for c = 1:numel(ch)
        if isprop(ch(c), 'XData') && isprop(ch(c), 'YData')
            x = ch(c).XData(:); y = ch(c).YData(:);
            in = x >= win(1) & x <= win(2) & isfinite(y);
            if any(in)
                ylo = min(ylo, min(y(in))); yhi = max(yhi, max(y(in)));
            end
        end
    end
    if isfinite(ylo) && isfinite(yhi) && yhi > ylo
        pad = 0.05 * (yhi - ylo);
        ylim(ax, [ylo - pad, yhi + pad]);
    end
end

function sigma = black76_iv_otm_direct_safe(F, K, T, C_call, P_put)
    try
        if K >= F
            sigma = black76_iv_call_local(F, K, T, C_call);
        else
            sigma = black76_iv_put_local(F, K, T, P_put);
        end
    catch
        sigma = NaN;
    end
end

function price = black76_put_price_local(F, K, T, sigma)
    if sigma <= 0
        price = max(K - F, 0);
        return;
    end
    vol = sigma * sqrt(max(T, 1e-20));
    d1 = (log(F./K) + 0.5*vol.^2) ./ vol;
    d2 = d1 - vol;
    Nd1 = 0.5*(1 + erf(d1/sqrt(2)));
    Nd2 = 0.5*(1 + erf(d2/sqrt(2)));
    price = K .* (1 - Nd2) - F .* (1 - Nd1);
end

function iv = black76_iv_put_local(F, K, T, P)
    if P <= 0 || ~isfinite(P), iv = NaN; return; end
    intrinsic = max(K - F, 0);
    if P <= intrinsic + 1e-14
        iv = 1e-12;
        return;
    end
    f = @(sigma) black76_put_price_local(F, K, T, sigma) - P;
    a = 1e-12; b = 5; fa = f(a); fb = f(b);
    if ~isfinite(fa) || ~isfinite(fb), iv = NaN; return; end
    if fa*fb > 0
        b = 50; fb = f(b);
        if fa*fb > 0 || ~isfinite(fb), iv = NaN; return; end
    end
    for it = 1:80
        c = 0.5*(a+b); fc = f(c);
        if ~isfinite(fc), iv = NaN; return; end
        if abs(fc) < 1e-10, iv = c; return; end
        if fa*fc <= 0, b = c; fb = fc;
        else, a = c; fa = fc;
        end
    end
    iv = 0.5*(a+b);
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

function rel = safe_rel_error(err, base)
    rel = err(:) ./ max(abs(base(:)), 1e-12);
end

function val = max_abs_finite(x)
    x = x(:);
    x = x(isfinite(x));
    if isempty(x)
        val = NaN;
    else
        val = max(abs(x));
    end
end

function val = mass_weighted_mean_abs(resid, weights)
    [r, w] = valid_weighted_values(resid, weights);
    if isempty(r)
        val = NaN;
        return;
    end
    val = sum(w .* abs(r)) / sum(w);
end

function val = mass_weighted_rms(resid, weights)
    [r, w] = valid_weighted_values(resid, weights);
    if isempty(r)
        val = NaN;
        return;
    end
    val = sqrt(sum(w .* (r.^2)) / sum(w));
end

function val = mass_weighted_abs_quantile(resid, weights, q)
    [r, w] = valid_weighted_values(resid, weights);
    if isempty(r)
        val = NaN;
        return;
    end
    [abs_r, idx] = sort(abs(r));
    w = w(idx);
    cw = cumsum(w) ./ sum(w);
    hit = find(cw >= q, 1, 'first');
    val = abs_r(hit);
end

function [r, w] = valid_weighted_values(resid, weights)
    r = resid(:);
    w = weights(:);
    valid = isfinite(r) & isfinite(w) & w > 0;
    r = r(valid);
    w = w(valid);
end

function out = residual_alignment_check(diag, run_info)
    out = struct();
    if ~isstruct(run_info) || ~isfield(run_info, 'final_metrics')
        return;
    end

    M = run_info.final_metrics;
    pairs = {
        'mass', abs(diag.mass_residual), 'abs_mass'
        'C1',   diag.max_abs_C1_joint,   'max_abs_C1'
        'CV',   diag.max_abs_CV_joint,   'max_abs_CV'
        'C2',   diag.max_abs_C2_joint,   'max_abs_C2'
    };

    for i = 1:size(pairs, 1)
        label = pairs{i, 1};
        diag_val = pairs{i, 2};
        metric_field = pairs{i, 3};
        if isfield(M, metric_field)
            out.([label, '_diag']) = diag_val;
            out.([label, '_algorithm']) = M.(metric_field);
            out.([label, '_abs_diff']) = abs(diag_val - M.(metric_field));
        end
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
    d1 = (log(S0./K) + (r - q).*T + 0.5*vol.^2) ./ vol;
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
