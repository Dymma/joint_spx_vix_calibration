function [xgrid, q_opt, C_fit_at_Kmkt, iv_mkt, iv_fit, info] = ...
    fit_vix_density_market_qp(Kmkt, Cmarket, Fvix, T, opts)
% Directly fits a nonnegative VIX density to market undiscounted VIX calls,
% with exact mass and mean constraints. No post-hoc tail replacement or tilt.

if nargin < 5, opts = struct(); end
opts = local_defaults(opts, Fvix, Kmkt);

Kmkt = Kmkt(:);
Cmarket = Cmarket(:);
valid = isfinite(Kmkt) & isfinite(Cmarket) & Kmkt > 0 & Cmarket >= 0;
K = Kmkt(valid);
C = Cmarket(valid);

iv_mkt = nan(size(Kmkt));
for i = 1:numel(Kmkt)
    if valid(i)
        iv_mkt(i) = black76_iv_call_local(Fvix, Kmkt(i), T, Cmarket(i));
    end
end

atm_idx = find_closest(K, Fvix);
atm_iv = black76_iv_call_local(Fvix, K(atm_idx), T, C(atm_idx));
if ~isfinite(atm_iv) || atm_iv <= 1e-4
    atm_iv = 0.80;
end

xgrid = linspace(opts.x_min, opts.x_max, opts.Nx)';
q_prior = lognormal_prior_mean_F(xgrid, Fvix, atm_iv * sqrt(max(T,1e-8)));

solver_opts = struct();
solver_opts.weight_type = opts.weight_type;
solver_opts.reg_curv = opts.reg_curv;
solver_opts.reg_prior = opts.reg_prior;
solver_opts.verbose = opts.verbose;
[q_opt, info_core] = solve_density_from_calls_qp(xgrid, K, C, Fvix, q_prior, solver_opts);

C_fit_at_Kmkt = zeros(size(Kmkt));
for i = 1:numel(Kmkt)
    C_fit_at_Kmkt(i) = trapz(xgrid, max(xgrid - Kmkt(i), 0) .* q_opt);
end

iv_fit = nan(size(Kmkt));
for i = 1:numel(Kmkt)
    if valid(i)
        iv_fit(i) = black76_iv_call_local(Fvix, Kmkt(i), T, C_fit_at_Kmkt(i));
    end
end

info = info_core;
info.rmse_price = sqrt(mean((C_fit_at_Kmkt(valid) - C).^2));
info.max_abs_err = max(abs(C_fit_at_Kmkt(valid) - C));
info.mean = trapz(xgrid, xgrid .* q_opt);
info.second_moment = trapz(xgrid, xgrid.^2 .* q_opt);

if opts.verbose
    fprintf('  VIX direct-fit mean = %.6f (target=%.6f)\n', info.mean, Fvix);
    fprintf('  VIX price RMSE = %.6g, max abs err = %.6g\n', info.rmse_price, info.max_abs_err);
end

if opts.plotFigure
    Kdense = linspace(min(K), max(K), 300)';
    Cfit_dense = arrayfun(@(kk) trapz(xgrid, max(xgrid - kk, 0) .* q_opt), Kdense);
    iv_dense = arrayfun(@(kk,cc) black76_iv_call_local(Fvix, kk, T, cc), Kdense, Cfit_dense);

    fh1 = figure('Color','w','Position',[100 100 900 450]);
    plot(Kdense, 100*iv_dense, '-k', 'LineWidth', 1.5); hold on;
    plot(Kmkt(valid), 100*iv_mkt(valid), 'o', 'MarkerFaceColor',[0 0.7 0], 'MarkerEdgeColor','k');
    xline(Fvix, '--r', 'LineWidth', 1.2);
    grid on; xlabel('VIX strike'); ylabel('IV (%)');
    title('VIX smile: market vs direct density fit');
    legend('Fitted','Market','VIX future','Location','best');
    save_local_fig(fh1, opts.save_dir, [opts.plot_prefix '_smile'], opts.dpi);

    fh2 = figure('Color','w','Position',[100 100 900 350]);
    plot(xgrid, q_opt, '-k', 'LineWidth', 1.5); hold on;
    xline(Fvix, '--r', 'LineWidth', 1.2);
    grid on; xlabel('VIX'); ylabel('Density');
    title('VIX density (direct market fit)');
    save_local_fig(fh2, opts.save_dir, [opts.plot_prefix '_density'], opts.dpi);
end
end

function opts = local_defaults(opts, F, Kmkt)
if ~isfield(opts,'Nx'), opts.Nx = 1200; end
if ~isfield(opts,'x_min'), opts.x_min = max(1e-4, 0.25 * F); end
if ~isfield(opts,'x_max'), opts.x_max = max(1.2 * max(Kmkt), 4.0 * F); end
if ~isfield(opts,'weight_type'), opts.weight_type = 'rel'; end
if ~isfield(opts,'reg_curv'), opts.reg_curv = 1e-5; end
if ~isfield(opts,'reg_prior'), opts.reg_prior = 1e-8; end
if ~isfield(opts,'plotFigure'), opts.plotFigure = true; end
if ~isfield(opts,'verbose'), opts.verbose = true; end
if ~isfield(opts,'save_dir'), opts.save_dir = ''; end
if ~isfield(opts,'plot_prefix'), opts.plot_prefix = 'vix_direct_fit'; end
if ~isfield(opts,'dpi'), opts.dpi = 300; end
end
