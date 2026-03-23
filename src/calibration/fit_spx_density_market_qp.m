function [xgrid, q_init, q_opt, C_fit_at_Kmkt, implVol_market, implVol_fit, info] = ...
    fit_spx_density_market_qp(Kmkt, Vmarket, OptType, F, DF, T, S0, q, opts)
% recover a continuous SPX terminal density from market option prices
%
% takes SPX strikes and undiscounted calls
% builds a density-recovery problem
% solves for a nonnegative density matching mass and mean, with regularization

if nargin < 9, opts = struct(); end
opts = local_defaults(opts, F, Kmkt);

Kmkt = Kmkt(:); Vmarket = Vmarket(:);
N = numel(Kmkt);
if isstring(OptType) || ischar(OptType), OptType = cellstr(OptType); end
OptType = lower(strtrim(OptType(:)));

if T <= 0, error('T must be positive'); end
r = -log(max(DF, eps)) / T;

%% Convert to undiscounted calls and market IVs
C_disc = nan(N,1);
for i = 1:N
    if strcmp(OptType{i}, 'c')
        C_disc(i) = Vmarket(i);
    elseif strcmp(OptType{i}, 'p')
        C_disc(i) = Vmarket(i) + DF * (F - Kmkt(i));
    else
        error('OptType must contain only c/p');
    end
end
C_undisc = C_disc ./ DF;
valid = isfinite(C_undisc) & C_undisc >= 0;
K = Kmkt(valid);
C = C_undisc(valid);

implVol_market = nan(N,1);
for i = 1:N
    if isfinite(C_disc(i)) && C_disc(i) >= 0
        implVol_market(i) = bs_iv_call_local(S0, Kmkt(i), r, q, T, C_disc(i));
    end
end

if numel(K) < 6, error('Too few valid market points.'); end

%% Grid and prior
xgrid = linspace(opts.x_min, opts.x_max, opts.Nx)';
if xgrid(1) <= 0
    error('xgrid must stay strictly positive for log-moment computations.');
end

atm_idx = find_closest(K, F);
atm_iv = implVol_market(valid);
atm_iv = atm_iv(atm_idx);
if ~isfinite(atm_iv) || atm_iv <= 1e-4
    atm_iv = 0.20;
end
q_init = lognormal_prior_mean_F(xgrid, F, atm_iv * sqrt(max(T,1e-8)));

%% Build and solve constrained density fit
solver_opts = struct();
solver_opts.weight_type = opts.weight_type;
solver_opts.reg_curv = opts.reg_curv;
solver_opts.reg_prior = opts.reg_prior;
solver_opts.verbose = opts.verbose;
solver_opts.target_log_moment = [];
solver_opts.log_contract_tau = [];
if isfield(opts, 'target_log_moment')
    solver_opts.target_log_moment = opts.target_log_moment;
    solver_opts.log_contract_tau = opts.log_contract_tau;
end

[q_opt, info_core] = solve_density_from_calls_qp(xgrid, K, C, F, q_init, solver_opts);

%% Reprice and invert to IV
C_fit_at_Kmkt = nan(N,1);
for i = 1:N
    C_fit_at_Kmkt(i) = trapz(xgrid, max(xgrid - Kmkt(i), 0) .* q_opt);
end

implVol_fit = nan(N,1);
for i = 1:N
    if isfinite(C_disc(i)) && C_disc(i) >= 0
        C_disc_fit = DF * C_fit_at_Kmkt(i);
        implVol_fit(i) = bs_iv_call_local(S0, Kmkt(i), r, q, T, C_disc_fit);
    end
end

%% Diagnostics
info = info_core;
info.rmse_price = sqrt(mean((C_fit_at_Kmkt(valid) - C).^2));
info.max_abs_err = max(abs(C_fit_at_Kmkt(valid) - C));
info.mean = trapz(xgrid, xgrid .* q_opt);
if isfield(opts, 'target_log_moment')
    info.log_moment = trapz(xgrid, (-(2/opts.log_contract_tau) * log(xgrid)) .* q_opt);
end

if opts.verbose
    fprintf('Pre-prior mean = %.6f, post-fit mean = %.6f\n', trapz(xgrid, xgrid .* q_init), info.mean);
    fprintf('Price RMSE = %.6g, max abs err = %.6g\n', info.rmse_price, info.max_abs_err);
end

%% Plots
if opts.plotFigure
    Kdense = linspace(min(K), max(K), 400)';
    Cfit_dense = arrayfun(@(kk) trapz(xgrid, max(xgrid - kk, 0) .* q_opt), Kdense);
    iv_fit_dense = arrayfun(@(kk,cc) bs_iv_call_local(S0, kk, r, q, T, DF * cc), Kdense, Cfit_dense);

    fh1 = figure('Color','w','Position',[100 100 900 500]);
    plot(Kdense, 100*iv_fit_dense, '-k', 'LineWidth', 1.5); hold on;
    plot(Kmkt, 100*implVol_market, 'o', 'MarkerFaceColor',[0 0.7 0], 'MarkerEdgeColor','k');
    xline(F, '--r', 'LineWidth', 1.2);
    grid on; xlabel('Strike'); ylabel('IV (%)');
    title('SPX smile: market vs direct density fit');
    legend('Fitted', 'Market', 'Forward', 'Location','best');
    save_local_fig(fh1, opts.save_dir, [opts.plot_prefix '_smile'], opts.dpi);

    fh2 = figure('Color','w','Position',[100 100 900 350]);
    plot(xgrid, q_opt, '-k', 'LineWidth', 1.5); hold on;
    xline(F, '--r', 'LineWidth', 1.2);
    grid on; xlabel('S_T'); ylabel('Density');
    title('SPX terminal density (direct market fit)');
    save_local_fig(fh2, opts.save_dir, [opts.plot_prefix '_density'], opts.dpi);
end
end

function opts = local_defaults(opts, F, Kmkt)
if ~isfield(opts,'Nx'), opts.Nx = 1600; end
if ~isfield(opts,'x_min'), opts.x_min = max(1e-3, min([0.4*F; 0.5*min(Kmkt)])); end
if ~isfield(opts,'x_max'), opts.x_max = max([1.8*F; 1.25*max(Kmkt)]); end
if ~isfield(opts,'weight_type'), opts.weight_type = 'rel'; end
if ~isfield(opts,'reg_curv'), opts.reg_curv = 1e-8; end
if ~isfield(opts,'reg_prior'), opts.reg_prior = 1e-10; end
if ~isfield(opts,'plotFigure'), opts.plotFigure = true; end
if ~isfield(opts,'verbose'), opts.verbose = true; end
if ~isfield(opts,'save_dir'), opts.save_dir = ''; end
if ~isfield(opts,'plot_prefix'), opts.plot_prefix = 'spx_direct_fit'; end
if ~isfield(opts,'dpi'), opts.dpi = 300; end
end
