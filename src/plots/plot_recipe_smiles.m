function plot_recipe_smiles(prior, theta, legs, out_png, meta)
%PLOT_RECIPE_SMILES  Recipe result: the three joint smiles only (no heatmaps),
%   with the snapshot date, per-leg metrics, and BOTH sides of eq-(4.2) in the
%   header. legs from load_guyon_strikes_csv or synthesized (fields K, forward,
%   tau_d, guyon_fig_iv_pct). meta fields:
%     .date_str  e.g. '2018-08-01'
%     .run_info  (from run_guyon_joint_calibration; residual metrics)
%     .cs2       (from build_consistent_s2_varswap; eq-4.2 LHS/RHS)
%     .visible   'off' (default) | 'on'

    if nargin < 5, meta = struct(); end
    vis = 'off'; if isfield(meta,'visible') && ~isempty(meta.visible), vis = meta.visible; end

    phi = guyon_phi_functions(prior, theta);
    mu  = phi.weighted_mass;  mu = mu / sum(mu(:));
    s1 = prior.s1_grid(:); v = prior.v_grid(:); s2 = prior.s2_grid;
    nS1 = numel(s1); nV = numel(v); nZ = size(s2,3);
    S1_3d = repmat(reshape(s1,[nS1,1,1]),[1,nV,nZ]);
    V_3d  = repmat(reshape(v ,[1,nV,1]),[nS1,1,nZ]);
    F1e = sum(mu(:).*S1_3d(:));  FVe = sum(mu(:).*V_3d(:));  F2e = sum(mu(:).*s2(:));

    hfig = figure('Color','w','Position',[40 40 1700 560],'Visible',vis);

    L = legs.SPX_T1;
    [ivj, ivm, Kp] = leg_iv(mu, S1_3d, F1e, L.K(:), L.guyon_fig_iv_pct(:), L.tau_d/365);
    subplot(1,3,1); smile_panel(Kp, ivm, ivj, L.forward, 'SPX T_1', 'Strike');

    LV = legs.VIX;
    [ivj, ivm, Kp] = leg_iv(mu, 100*V_3d, 100*FVe, LV.K(:), LV.guyon_fig_iv_pct(:), LV.tau_d/365);
    subplot(1,3,2); smile_panel(Kp, ivm, ivj, LV.forward, 'VIX', 'VIX strike');

    L2 = legs.SPX_T2;
    [ivj, ivm, Kp] = leg_iv(mu, s2, F2e, L2.K(:), L2.guyon_fig_iv_pct(:), L2.tau_d/365);
    subplot(1,3,3); smile_panel(Kp, ivm, ivj, L2.forward, 'SPX T_2', 'Strike');

    % ---- header: date, metrics, eq-(4.2) both sides ----
    lines = {};
    dstr = ''; if isfield(meta,'date_str'), dstr = meta.date_str; end
    lines{end+1} = sprintf('Joint SPX/VIX calibration — %s  (T_1=%dd, T_2=%dd, F_V=%.2f)', ...
        dstr, legs.SPX_T1.tau_d, legs.SPX_T2.tau_d, legs.VIX.forward);
    if isfield(meta,'run_info') && ~isempty(meta.run_info)
        r = meta.run_info.last_step_info.residuals;
        lines{end+1} = sprintf(['max|C_1|=%.3f   max|C_V|=%.1e   max|C_2|=%.3f   ' ...
            'martingale=%.1e   consistency=%.1e   (%d iters)'], ...
            max(abs(r.C1)), max(abs(r.CV)), max(abs(r.C2)), ...
            max(abs(r.DS(:))), max(abs(r.DL(:))), meta.run_info.n_iter);
    end
    if isfield(meta,'cs2') && ~isempty(meta.cs2)
        c = meta.cs2;
        lines{end+1} = sprintf(['eq-(4.2):  LHS E_2[L(S_2)]-E_1[L(F_{12}S_1)] = %.6f   ' ...
            'RHS E^V[V^2] = %.6f   (raw LHS %.6f, rel %+.2f%% \\rightarrow %+.2f%%)'], ...
            c.gap_after, c.sigma12_sq, c.gap0, 100*c.rel_before, 100*c.rel_after);
    end
    sgtitle(lines, 'FontSize', 11, 'FontWeight', 'bold', 'Interpreter', 'tex');

    exportgraphics(hfig, out_png, 'Resolution', 200);
    if strcmp(vis,'off'), close(hfig); end
end

function [ivj, ivm, Kp] = leg_iv(mu, grid3d, Feff, Kp, ivm, T)
    ivj = nan(numel(Kp),1);
    glo = min(grid3d(:)); ghi = max(grid3d(:));
    for i = 1:numel(Kp)
        K = Kp(i);
        if K < glo || K > ghi, continue; end
        C = sum(mu(:).*max(grid3d(:)-K,0));
        P = sum(mu(:).*max(K-grid3d(:),0));
        ivj(i) = b76_iv_otm(Feff, K, T, C, P)*100;
    end
end

function smile_panel(K, ivm, ivj, F, lab, xlab)
    [K,o] = sort(K(:)); ivm = ivm(o); ivj = ivj(o);
    plot(K, ivm, 'go', 'MarkerFaceColor',[0 0.7 0], 'MarkerSize',6); hold on;
    plot(K, ivj, 'r--', 'LineWidth', 1.8);
    if ~isempty(F), xline(F,'--b','LineWidth',1.0); end
    xlabel(xlab); ylabel('IV (%)'); title([lab ' OTM implied vols']);
    legend('Market','Joint fit','Forward','Location','best');
    grid on; hold off;
end

function sigma = b76_iv_otm(F, K, T, C_call, P_put)
    try
        if K >= F, sigma = b76_iv(F, K, T, C_call, 'c');
        else,      sigma = b76_iv(F, K, T, P_put,  'p');
        end
    catch
        sigma = NaN;
    end
end

function iv = b76_iv(F, K, T, Px, cp)
    if Px <= 0 || ~isfinite(Px), iv = NaN; return; end
    if cp == 'c', intrinsic = max(F-K,0); else, intrinsic = max(K-F,0); end
    if Px <= intrinsic + 1e-14, iv = 1e-12; return; end
    f = @(s) b76_px(F,K,T,s,cp) - Px;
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
        if fa*fc <= 0, b = c; fb = fc; else, a = c; fa = fc; end
    end
    iv = 0.5*(a+b);
end

function px = b76_px(F, K, T, s, cp)
    if s <= 0
        if cp == 'c', px = max(F-K,0); else, px = max(K-F,0); end
        return;
    end
    vol = s*sqrt(max(T,1e-20));
    d1 = (log(F./K) + 0.5*vol.^2)./vol;  d2 = d1 - vol;
    N = @(x) 0.5*(1+erf(x/sqrt(2)));
    if cp == 'c', px = F*N(d1) - K*N(d2); else, px = K*N(-d2) - F*N(-d1); end
end
