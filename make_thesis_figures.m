% MAKE_THESIS_FIGURES  Publication-grade figures for the dissertation.
% Style: one message per figure, three smile panels per row, serif fonts,
% restrained palette (black market markers, single accent line), no in-figure
% metric headers (numbers belong in tables/captions), vector PDF output.
% All figures are regenerated from saved run states; nothing is recalibrated.
clear; clc; restoredefaultpath; addpath(genpath('src'));

repo = pwd;
figdir = fullfile(repo, 'dissertation', 'figures');

S  = load('exps/2018_08_01_floor/run_state.mat');               % wide-strike run (puzzle)
R91 = load('exps/guyon_fig91_repro/run_state.mat');             % reference strikes, no enforcement
Ra = load('exps/guyon_recipe_2018_08_01/run_state.mat');        % recipe, three dates
Rb = load('exps/guyon_recipe_2021_11_19/run_state.mat');
Rc = load('exps/guyon_recipe_2020_12_28/run_state.mat');

%% 1) Marginal fits, 2018 (market dots + fitted marginal curve)
P = base_panels_from_diags(S);
for i = 1:3, P(i).iv_joint = []; end          % marginals only
make_smile_row(P, fullfile(figdir,'fig_marg_2018.pdf'), 'marg');

%% 2) The puzzle figure: wide-strike joint fit vs market, 2018
P = base_panels_from_diags(S);
[P(1).iv_joint, P(2).iv_joint, P(3).iv_joint] = joint_leg_ivs(S.prior, S.theta_star, ...
    {P.K}, [S.T_1, S.T_vix, S.T_2]);
make_smile_row(P, fullfile(figdir,'fig_puzzle_2018.pdf'), 'joint');

%% 3) Convergence history, 2018 wide run (single panel)
make_convergence(S.run_info.history, fullfile(figdir,'fig_conv_2018.pdf'));

%% 4) Reference-strike reproduction without enforcement, 2018
P = panels_from_legs(R91.legs);
[P(1).iv_joint, P(2).iv_joint, P(3).iv_joint] = joint_leg_ivs(R91.prior, R91.theta_star, ...
    {P.K}, [R91.legs.SPX_T1.tau_d, R91.legs.VIX.tau_d, R91.legs.SPX_T2.tau_d]/365);
make_smile_row(P, fullfile(figdir,'fig_fig91_2018.pdf'), 'jointonly');

%% 5) Recipe figures, three dates
jobs = {Ra, 'fig_recipe_2018.pdf'; Rb, 'fig_recipe_2021.pdf'; Rc, 'fig_recipe_2020.pdf'};
for j = 1:size(jobs,1)
    R = jobs{j,1};
    P = panels_from_legs(R.legs);
    [P(1).iv_joint, P(2).iv_joint, P(3).iv_joint] = joint_leg_ivs(R.prior, R.theta_star, ...
        {P.K}, [R.legs.SPX_T1.tau_d, R.legs.VIX.tau_d, R.legs.SPX_T2.tau_d]/365);
    make_smile_row(P, fullfile(figdir, jobs{j,2}), 'jointonly');
end

%% 6) Strike-window overlay, SPX-T2 2018: wide market vs liquid band
P = base_panels_from_diags(S);
[~, ~, ivj3] = joint_leg_ivs(S.prior, S.theta_star, {P.K}, [S.T_1, S.T_vix, S.T_2]);
p2 = P(3); p2.iv_joint = ivj3;
make_overlay(p2, [2525 3045], fullfile(figdir,'fig_overlay_2018.pdf'));

fprintf('All thesis figures written to %s\n', figdir);

%% ------------------------- panel builders -------------------------
function P = base_panels_from_diags(S)
    P = struct('K',{},'iv_mkt',{},'iv_marg',{},'iv_joint',{},'F',{},'ttl',{},'xlab',{});
    d = S.spx1Diag;
    P(1) = pnl(d.Kmkt(:), 100*d.iv_mkt(:), 100*d.iv_fit(:), [], S.F_1, 'SPX, maturity T_1', 'Strike');
    d = S.vixDiag;
    P(2) = pnl(100*d.Kmkt(:), 100*d.iv_mkt(:), 100*d.iv_fit(:), [], S.Fvix, 'VIX, maturity T_1', 'VIX strike');
    d = S.spx2Diag;
    P(3) = pnl(d.Kmkt(:), 100*d.iv_mkt(:), 100*d.iv_fit(:), [], S.F_2, 'SPX, maturity T_2', 'Strike');
end

function P = panels_from_legs(legs)
    P = struct('K',{},'iv_mkt',{},'iv_marg',{},'iv_joint',{},'F',{},'ttl',{},'xlab',{});
    L = legs.SPX_T1;
    P(1) = pnl(L.K(:), L.guyon_fig_iv_pct(:), [], [], L.forward, 'SPX, maturity T_1', 'Strike');
    L = legs.VIX;
    P(2) = pnl(L.K(:), L.guyon_fig_iv_pct(:), [], [], L.forward, 'VIX, maturity T_1', 'VIX strike');
    L = legs.SPX_T2;
    P(3) = pnl(L.K(:), L.guyon_fig_iv_pct(:), [], [], L.forward, 'SPX, maturity T_2', 'Strike');
end

function p = pnl(K, ivm, ivg, ivj, F, ttl, xlab)
    good = isfinite(K) & isfinite(ivm);
    [K, o] = sort(K(good)); ivm = subsel(ivm, good, o);
    ivg = subsel(ivg, good, o); ivj = subsel(ivj, good, o);
    p = struct('K',K,'iv_mkt',ivm,'iv_marg',ivg,'iv_joint',ivj,'F',F,'ttl',ttl,'xlab',xlab);
end

function y = subsel(y, good, o)
    if isempty(y), return; end
    y = y(good); y = y(o);
end

%% ------------------------- joint IVs -------------------------
function [iv1, iv2, iv3] = joint_leg_ivs(prior, theta, Ks, Ts)
    phi = guyon_phi_functions(prior, theta);
    mu = phi.weighted_mass; mu = mu / sum(mu(:));
    s1 = prior.s1_grid(:); v = prior.v_grid(:); s2 = prior.s2_grid;
    [n1, nV, nZ] = size(s2);
    G1 = repmat(reshape(s1,[n1,1,1]),[1,nV,nZ]);
    GV = 100 * repmat(reshape(v,[1,nV,1]),[n1,1,nZ]);
    iv1 = leg_iv(mu, G1, Ks{1}, Ts(1));
    iv2 = leg_iv(mu, GV, Ks{2}, Ts(2));
    iv3 = leg_iv(mu, s2, Ks{3}, Ts(3));
end

function iv = leg_iv(mu, g, K, T)
    Feff = sum(mu(:).*g(:));
    iv = nan(numel(K),1);
    glo = min(g(:)); ghi = max(g(:));
    for i = 1:numel(K)
        if K(i) < glo || K(i) > ghi, continue; end
        C = sum(mu(:).*max(g(:)-K(i),0));
        P = sum(mu(:).*max(K(i)-g(:),0));
        iv(i) = 100 * b76_iv_otm(Feff, K(i), T, C, P);
    end
end

%% ------------------------- figure drawing -------------------------
function make_smile_row(P, out_pdf, mode)
    hf = figure('Color','w','Position',[80 80 1280 340],'Visible','off');
    tl = tiledlayout(1,3,'TileSpacing','compact','Padding','compact'); %#ok<NASGU>
    for i = 1:3
        ax = nexttile; hold(ax,'on');
        style_axes(ax);
        p = P(i);
        hM = plot(ax, p.K, p.iv_mkt, 'o', 'Color','k', 'MarkerSize',4.5, 'LineWidth',0.75);
        hG = []; hJ = [];
        if ~isempty(p.iv_marg)
            hG = plot(ax, p.K, p.iv_marg, '-', 'Color',[0.55 0.55 0.55], 'LineWidth',1.0);
        end
        if ~isempty(p.iv_joint)
            m = isfinite(p.iv_joint);
            hJ = plot(ax, p.K(m), p.iv_joint(m), '-', 'Color',[0 0.20 0.55], 'LineWidth',1.4);
        end
        xline(ax, p.F, ':', 'Color',[0.45 0.45 0.45], 'LineWidth',0.8, 'HandleVisibility','off');
        title(ax, p.ttl, 'FontWeight','normal');
        xlabel(ax, p.xlab);
        if i == 1, ylabel(ax, 'Implied volatility (%)'); end
        if i == 1
            hs = hM; ls = {'Market'};
            if ~isempty(hG), hs(end+1) = hG; ls{end+1} = 'Marginal fit'; end %#ok<AGROW>
            if ~isempty(hJ), hs(end+1) = hJ; ls{end+1} = 'Joint model'; end %#ok<AGROW>
            legend(ax, hs, ls, 'Location','northeast', 'Box','off');
        end
        hold(ax,'off');
    end
    if strcmp(mode,'x'), end %#ok<*STREMP>
    exportgraphics(hf, out_pdf, 'ContentType','vector');
    close(hf);
end

function make_convergence(H, out_pdf)
    hf = figure('Color','w','Position',[80 80 760 420],'Visible','off');
    ax = axes(hf); hold(ax,'on'); style_axes(ax);
    it = H.iter(:);
    semilogy(ax, it, H.max_abs_C1,  '-',  'Color','k',              'LineWidth',1.1);
    semilogy(ax, it, H.max_abs_CV,  '-',  'Color',[0.55 0.55 0.55], 'LineWidth',1.1);
    semilogy(ax, it, H.max_abs_C2,  '-',  'Color',[0 0.20 0.55],    'LineWidth',1.4);
    semilogy(ax, it, H.max_abs_DS,  '--', 'Color','k',              'LineWidth',1.0);
    semilogy(ax, it, H.max_abs_DL,  '--', 'Color',[0.55 0.55 0.55], 'LineWidth',1.0);
    set(ax,'YScale','log');
    xlabel(ax,'Sweep'); ylabel(ax,'Maximum absolute residual');
    legend(ax, {'SPX $T_1$ options','VIX options','SPX $T_2$ options', ...
        'Martingale','Consistency'}, 'Interpreter','latex', ...
        'Location','eastoutside', 'Box','off');
    hold(ax,'off');
    exportgraphics(hf, out_pdf, 'ContentType','vector');
    close(hf);
end

function make_overlay(p, band, out_pdf)
    hf = figure('Color','w','Position',[80 80 780 450],'Visible','off');
    ax = axes(hf); hold(ax,'on'); style_axes(ax);
    iv = p.iv_mkt(isfinite(p.iv_mkt));
    yl = [max(0, min(iv)-1), max(iv)+2];
    % shaded liquid band
    patch(ax, [band(1) band(2) band(2) band(1)], [yl(1) yl(1) yl(2) yl(2)], ...
        [0.90 0.93 0.98], 'EdgeColor','none', 'HandleVisibility','off');
    inb = p.K>=band(1) & p.K<=band(2);
    % wide market dots (outside band grey, inside band black-filled)
    hM = plot(ax, p.K(~inb), p.iv_mkt(~inb), 'o', 'Color',[0.6 0.6 0.6], ...
        'MarkerSize',4, 'LineWidth',0.6);
    hB = plot(ax, p.K(inb), p.iv_mkt(inb), 'o', 'Color','k', ...
        'MarkerFaceColor','k', 'MarkerSize',4);
    % joint model fit (plotted where the model has support)
    m = isfinite(p.iv_joint);
    hJ = plot(ax, p.K(m), p.iv_joint(m), '-', 'Color',[0 0.20 0.55], 'LineWidth',1.6);
    xline(ax, p.F, ':', 'Color',[0.45 0.45 0.45], 'LineWidth',0.8, 'HandleVisibility','off');
    ylim(ax, yl); xlim(ax, [min(p.K) max(p.K)]);
    xlabel(ax, 'SPX strike at T_2'); ylabel(ax, 'Implied volatility (%)');
    text(ax, mean(band), yl(2)-0.6, 'liquid band', 'HorizontalAlignment','center', ...
        'FontName','Times', 'FontSize',10, 'Color',[0.30 0.30 0.50]);
    legend(ax, [hM hB hJ], {'Market (wide set)','Market (liquid band)','Joint model'}, ...
        'Location','north', 'Box','off');
    hold(ax,'off');
    exportgraphics(hf, out_pdf, 'ContentType','vector');
    close(hf);
end

function style_axes(ax)
    try, set(ax,'FontName','Times New Roman'); catch, set(ax,'FontName','Times'); end
    set(ax,'FontSize',11,'Box','off','TickDir','out','LineWidth',0.6);
    grid(ax,'off');
end

%% ------------------------- Black-76 inversion -------------------------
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
