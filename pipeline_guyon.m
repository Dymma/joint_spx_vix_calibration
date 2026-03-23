% Main pipeline to run the joint spx/vix calibration

clear; clc; close all;

restoredefaultpath;
addpath(genpath('src'));

if ~exist('./figures', 'dir')
    mkdir('./figures');
end

%% load data
load('data/AllData.mat', 'MarketData');

SPX_Opt = MarketData.SPX_Opt;
VIX_Opt = MarketData.VIX_Opt;
VIX_Fut = MarketData.VIX_Fut;

SPX_Opt_Interpolated = interpolate_spx_variance(SPX_Opt);

%% cut from the data to test
% todo: use some more comparable date
t_snap    = datetime('2021-11-19 15:45:00', 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
tau_T_vix = 61;
tau_T_spx = 60;
tau_T2    = 88;

S1_slice = SPX_Opt_Interpolated(SPX_Opt_Interpolated.t == t_snap & ...
                                SPX_Opt_Interpolated.tau_d == tau_T_spx, :);
S2_slice = SPX_Opt_Interpolated(SPX_Opt_Interpolated.t == t_snap & ...
                                SPX_Opt_Interpolated.tau_d == tau_T2, :);
VIX_slice = VIX_Opt(VIX_Opt.t == t_snap & VIX_Opt.tau_d == tau_T_vix, :);
VIX_fut_row = VIX_Fut(VIX_Fut.t == t_snap & VIX_Fut.tau_d == tau_T_vix, :);

T_val  = S1_slice.tau(1);
T2_val = S2_slice.tau(1);
delta  = T2_val - T_val;

F1 = S1_slice.F(1);
F2 = S2_slice.F(1);
F12 = F2 / F1;

Fvix_pts = VIX_fut_row.mid;
Fvix_dec = Fvix_pts / 100;

DF_vix = VIX_slice.P(1);
DF1 = S1_slice.P(1);
DF2 = S2_slice.P(1);

q1 = S1_slice.divyield(1);
q2 = S2_slice.divyield(1);
S0 = S1_slice.under_mid(1);

fprintf('Cut: %s\n', string(t_snap));
fprintf('T1 = %.4f yr, T2 = %.4f yr, delta = %.4f yr\n', T_val, T2_val, delta);
fprintf('F1 = %.4f, F2 = %.4f, F12 = %.6f\n', F1, F2, F12);
fprintf('FVIX = %.4f pts = %.6f dec\n', Fvix_pts, Fvix_dec);

%% build targets

% SPX_t1
S1_calls = S1_slice(strcmp(S1_slice.opt_type, 'c') & S1_slice.K >= F1, :);
S1_puts  = S1_slice(strcmp(S1_slice.opt_type, 'p') & S1_slice.K <  F1, :);

[K1_mkt, ia] = unique([S1_puts.K; S1_calls.K]);
V1_disc = [S1_puts.mid; S1_calls.mid];
V1_disc = V1_disc(ia);

OT1 = [repmat({'p'}, height(S1_puts), 1); repmat({'c'}, height(S1_calls), 1)];
OT1 = OT1(ia);

C1_undisc = mixed_to_undiscounted_calls(K1_mkt, V1_disc, OT1, F1, DF1);

% SPX_t2
S2_calls = S2_slice(strcmp(S2_slice.opt_type, 'c') & S2_slice.K >= F2, :);
S2_puts  = S2_slice(strcmp(S2_slice.opt_type, 'p') & S2_slice.K <  F2, :);

[K2_mkt, ib] = unique([S2_puts.K; S2_calls.K]);
V2_disc = [S2_puts.mid; S2_calls.mid];
V2_disc = V2_disc(ib);

OT2 = [repmat({'p'}, height(S2_puts), 1); repmat({'c'}, height(S2_calls), 1)];
OT2 = OT2(ib);

C2_undisc = mixed_to_undiscounted_calls(K2_mkt, V2_disc, OT2, F2, DF2);

% VIX
VIX_otm_calls = VIX_slice(strcmp(VIX_slice.opt_type, 'c') & VIX_slice.K >= Fvix_pts, :);
VIX_otm_puts  = VIX_slice(strcmp(VIX_slice.opt_type, 'p') & VIX_slice.K <  Fvix_pts, :);

C_from_puts_pts = VIX_otm_puts.mid ./ DF_vix + (Fvix_pts - VIX_otm_puts.K);
C_otm_calls_pts = VIX_otm_calls.mid ./ DF_vix;

Kv_pts = [VIX_otm_puts.K; VIX_otm_calls.K];
Cv_pts = [C_from_puts_pts; C_otm_calls_pts];

[Kv_pts, si] = sort(Kv_pts);
Cv_pts = Cv_pts(si);

[Kv_pts, ui] = unique(Kv_pts);
Cv_pts = Cv_pts(ui);

for i = 2:numel(Cv_pts)
    Cv_pts(i) = min(Cv_pts(i), Cv_pts(i-1));
end

keep = Kv_pts >= 0.3 * Fvix_pts & Kv_pts <= 3.0 * Fvix_pts & Cv_pts > 0;
Kv_pts = Kv_pts(keep);
Cv_pts = Cv_pts(keep);

Kv_dec = Kv_pts / 100;
Cv_dec = Cv_pts / 100;

fprintf('\nTarget:\n');
fprintf('  SPX T1 S = %d\n', numel(K1_mkt));
fprintf('  VIX S    = %d\n', numel(Kv_dec));
fprintf('  SPX T2 S = %d\n', numel(K2_mkt));

%% check consistency
VS1_mkt = variance_swap_from_spx_calls(K1_mkt, C1_undisc, F1, T_val);
VS2_mkt = variance_swap_from_spx_calls(K2_mkt, C2_undisc, F2, T2_val);
VS_spread = VS2_mkt * T2_val / delta - VS1_mkt * T_val / delta;

Kp = VIX_otm_puts.K;
Pp = VIX_otm_puts.mid ./ DF_vix;
Kc = VIX_otm_calls.K;
Cc = VIX_otm_calls.mid ./ DF_vix;

[Kp, ip] = sort(Kp); Pp = Pp(ip);
[Kc, ic] = sort(Kc); Cc = Cc(ic);

E_VIXsq_mkt = vix_second_moment_from_calls(Kp, Pp, Kc, Cc, Fvix_pts);

fprintf('\nCheck the consistency\n');
fprintf('VS1 market = %.6f (VIX=%.2f%%)\n', VS1_mkt, 100 * sqrt(VS1_mkt));
fprintf('VS2 market = %.6f (VIX=%.2f%%)\n', VS2_mkt, 100 * sqrt(VS2_mkt));
fprintf('VS spread = %.6f\n', VS_spread);
fprintf('E[VIX^2] = %.6f\n', E_VIXsq_mkt);
fprintf('Gap = %.6e\n', E_VIXsq_mkt - VS_spread);

%% Functions for displaying plots
% basically comparing functions across different methodologies

try
    spx_prof_opts = struct();
    spx_prof_opts.plotFigure = true;
    spx_prof_opts.verbose = true;
    spx_prof_opts.saveIVplot = './figures/prof_spx_T1_iv.png';
    spx_prof_opts.saveIVsmoothedPlot = './figures/prof_spx_T1_iv_smoothed.png';
    spx_prof_opts.saveCallsPlot = './figures/prof_spx_T1_calls.png';
    spx_prof_opts.saveCallsSmoothedPlot = './figures/prof_spx_T1_calls_smoothed.png';

    [xgrid_s1_prof, q1_init_prof, q1_opt_prof, ~, ~, ~, info_s1_prof] = ...
        plot_spx_smile_fmincon_density(K1_mkt, V1_disc, OT1, F1, DF1, T_val, S0, q1, spx_prof_opts);

    fprintf('SPX T1 density:\n');
    fprintf('pre-tilt mean = %.6f\n', info_s1_prof.pre_tilt_mean);
    fprintf('post-opt mean = %.6f\n', trapz(xgrid_s1_prof, xgrid_s1_prof .* q1_opt_prof));
    fprintf('price RMSE = %.6e\n', info_s1_prof.rmse_price);
catch ME
    warning('SPX T1 function failed: %s', ME.message);
end

try
    spx_prof_opts2 = struct();
    spx_prof_opts2.plotFigure = true;
    spx_prof_opts2.verbose = true;
    spx_prof_opts2.saveIVplot = './figures/prof_spx_T2_iv.png';
    spx_prof_opts2.saveIVsmoothedPlot = './figures/prof_spx_T2_iv_smoothed.png';
    spx_prof_opts2.saveCallsPlot = './figures/prof_spx_T2_calls.png';
    spx_prof_opts2.saveCallsSmoothedPlot = './figures/prof_spx_T2_calls_smoothed.png';

    [xgrid_s2_prof, q2_init_prof, q2_opt_prof, ~, ~, ~, info_s2_prof] = ...
        plot_spx_smile_fmincon_density(K2_mkt, V2_disc, OT2, F2, DF2, T2_val, S0, q2, spx_prof_opts2);

    fprintf('SPX T2 density:\n');
    fprintf('pre-tilt mean = %.6f\n', info_s2_prof.pre_tilt_mean);
    fprintf('post-opt mean = %.6f\n', trapz(xgrid_s2_prof, xgrid_s2_prof .* q2_opt_prof));
    fprintf('price RMSE = %.6e\n', info_s2_prof.rmse_price);
catch ME
    warning('SPX T2 function failed: %s', ME.message);
end

try
    vix_prof_opts = struct();
    vix_prof_opts.Nx = 800;
    vix_prof_opts.spline_smooth = 1e-3;
    vix_prof_opts.use_fmincon = true;
    vix_prof_opts.plotFigure = true;

    [xgrid_vix_pts_prof, q_vix_pts_prof, C_fit_prof, iv_mkt_prof, iv_fit_prof] = ...
        plot_vix_smile_guyon(Kv_pts, Cv_pts, Fvix_pts, T_val, vix_prof_opts);

    if all(~isnan(q_vix_pts_prof))
        mass_prof_vix = trapz(xgrid_vix_pts_prof, max(q_vix_pts_prof, 0));
        if mass_prof_vix > 0
            mean_prof_vix = trapz(xgrid_vix_pts_prof, xgrid_vix_pts_prof .* max(q_vix_pts_prof, 0)) / mass_prof_vix;
            fprintf('VIX density:\n');
            fprintf('raw mass = %.6f\n', mass_prof_vix);
            fprintf('raw mean pts = %.6f (target %.6f)\n', mean_prof_vix, Fvix_pts);
        end
    end

    fh_prof_vix_price = figure('Color', 'w', 'Position', [100 100 800 450], 'Visible', 'off');
    plot(Kv_pts, Cv_pts, 'ro', 'MarkerFaceColor', 'r'); hold on;
    plot(Kv_pts, C_fit_prof * 100, 'b-', 'LineWidth', 1.5);
    xlabel('VIX strike (pts)');
    ylabel('Undiscounted call price (pts)');
    title('Professor VIX price fit');
    legend('Market', 'Professor fit', 'Location', 'best');
    grid on;
    exportgraphics(fh_prof_vix_price, './figures/prof_vix_price_fit.png', 'Resolution', 300);
    close(fh_prof_vix_price);
catch ME
    warning('VIX function failed: %s', ME.message);
end

fprintf('NOTE: These outputs are only diagnostic, they do not serve as the final output of the distributions\n');

%% Production Marginals (qp, with 4.2 consistency)

% SPX T1 production density
xgrid_s1 = make_common_grid(K1_mkt, K1_mkt, 1600, 0.30, 0.15);
mu1_prior = lognormal_prior_mean_F(xgrid_s1, F1, 0.26);
mu1_prior = normalize_density(xgrid_s1, mu1_prior);

% Adjust as needed
qp_opts_T1 = struct();
qp_opts_T1.weight_type = 'rel';
qp_opts_T1.reg_curv = 5e-7;
qp_opts_T1.reg_prior = 5e-6;
qp_opts_T1.strike_weight_power = 1.0;

[mu1, info_mu1] = solve_density_from_calls_qp(xgrid_s1, K1_mkt, C1_undisc, F1, mu1_prior, qp_opts_T1);
mu1 = normalize_density(xgrid_s1, mu1);

E1L = log_contract_moment_from_density(xgrid_s1, mu1, T_val, F1);

fprintf('\nSPX T1 QP density:\n');
fprintf('mass = %.12f\n', trapz(xgrid_s1, mu1));
fprintf('mean = %.6f (target %.6f)\n', trapz(xgrid_s1, xgrid_s1 .* mu1), F1);
fprintf('E1[L] = %.6f\n', E1L);
fprintf('max abs call err = %.6e\n', info_mu1.max_call_abs_err);

% SPX T2 production density WITH log-contract
xgrid_s2 = make_common_grid(K2_mkt, K2_mkt, 1200, 0.20, 0.20);
mu2_prior = lognormal_prior_mean_F(xgrid_s2, F2, 0.24);
mu2_prior = normalize_density(xgrid_s2, mu2_prior);

%   E2[L] - E1[L] = E[VIX^2]
target_E2L = E1L + E_VIXsq_mkt;

% Adjust as needed
qp_opts_T2 = struct();
qp_opts_T2.weight_type = 'rel';
qp_opts_T2.reg_curv = 1e-6;
qp_opts_T2.reg_prior = 1e-5;
qp_opts_T2.target_log_moment = target_E2L;
qp_opts_T2.log_contract_tau = T2_val;
qp_opts_T2.log_contract_forward = F2;

[mu2, info_mu2] = solve_density_from_calls_qp(xgrid_s2, K2_mkt, C2_undisc, F2, mu2_prior, qp_opts_T2);
mu2 = normalize_density(xgrid_s2, mu2);

E2L = log_contract_moment_from_density(xgrid_s2, mu2, T2_val, F2);

fprintf('\nSPX T2 production QP density:\n');
fprintf('mass = %.12f\n', trapz(xgrid_s2, mu2));
fprintf('mean = %.6f (target %.6f)\n', trapz(xgrid_s2, xgrid_s2 .* mu2), F2);
fprintf('E2[L] = %.6f (target %.6f)\n', E2L, target_E2L);
fprintf('E2[L]-E1[L] = %.6f (target %.6f)\n', E2L - E1L, E_VIXsq_mkt);
fprintf('max abs call err = %.6e\n', info_mu2.max_call_abs_err);

% Vix Production Density
xgrid_v = make_common_grid(Kv_dec, Kv_dec, 1000, 0.25, 0.80);
muV_prior = lognormal_prior_mean_F(xgrid_v, Fvix_dec, 0.35);
muV_prior = normalize_density(xgrid_v, muV_prior);

vix_qp_opts = struct();
vix_qp_opts.weight_type = 'rel';
vix_qp_opts.reg_curv = 1e-7;
vix_qp_opts.reg_prior = 1e-5;

[muV, info_muV] = solve_density_from_calls_qp(xgrid_v, Kv_dec, Cv_dec, Fvix_dec, muV_prior, vix_qp_opts);
muV = normalize_density(xgrid_v, muV);

fprintf('\nVIX production QP density:\n');
fprintf('  mass = %.12f\n', trapz(xgrid_v, muV));
fprintf('  mean = %.6f (target %.6f)\n', trapz(xgrid_v, xgrid_v .* muV), Fvix_dec);
fprintf('  max abs call err = %.6e\n', info_muV.max_call_abs_err);

%% Build Guyon Grid (mean-preserving version)

nT_grid = 45;
nv_grid = 45;
nz_grid = 25;
alpha_tail = 0.01;

G = build_guyon_grid(xgrid_v, muV, xgrid_s1, mu1, xgrid_s2, mu2, ...
                     nT_grid, nv_grid, nz_grid, alpha_tail);

fprintf('\nGrid:\n');
fprintf('sum(G.muV .* G.wv)         = %.12f\n', sum(G.muV .* G.wv));
fprintf('sum(G.mu1 .* G.ws)         = %.12f\n', sum(G.mu1 .* G.ws));
fprintf('sum(G.v  .* G.muV .* G.wv) = %.12f\n', sum(G.v  .* G.muV .* G.wv));
fprintf('sum(G.s1 .* G.mu1 .* G.ws) = %.12f\n', sum(G.s1 .* G.mu1 .* G.ws));

%% Make sinkhorn targets
valid_K1 = K1_mkt >= G.s1_range(1) & K1_mkt <= G.s1_range(2);
K1_sink = K1_mkt(valid_K1);
C1_sink = C1_undisc(valid_K1);

s2_lo = F12 * G.s1_range(1) * exp(-max(G.v) * sqrt(delta) * 5 - max(G.v)^2 * delta / 2);
s2_hi = F12 * G.s1_range(2) * exp(+max(G.v) * sqrt(delta) * 5 - min(G.v)^2 * delta / 2);

valid_K2 = K2_mkt >= max(s2_lo, min(K2_mkt)) & K2_mkt <= min(s2_hi, max(K2_mkt));
K2_sink = K2_mkt(valid_K2);
C2_sink = C2_undisc(valid_K2);

valid_KV = Kv_dec >= max(G.v_range(1), 0.125) & Kv_dec <= G.v_range(2) & Cv_dec > 1e-8;
Kv_sink = Kv_dec(valid_KV);
Cv_sink = Cv_dec(valid_KV);

FV = Fvix_dec;

fprintf('\nSinkhorn targets: \n');
fprintf('  F1=%.4f, FV=%.6f, F12=%.6f, delta=%.4f yr\n', F1, FV, F12, delta);
fprintf('  S1: %d strikes, VIX: %d strikes, S2: %d strikes\n', ...
    numel(K1_sink), numel(Kv_sink), numel(K2_sink));

%% run sinkhorn algorithm
sink_opts = struct();
sink_opts.max_iter = 200;
sink_opts.tol = 1e-6;
sink_opts.verbose = true;
sink_opts.skip_tol = 1e-14;

[theta_params, sink_info] = guyon_sinkhorn( ...
    G, K1_sink, C1_sink, Kv_sink, Cv_sink, K2_sink, C2_sink, ...
    F1, FV, F12, delta, sink_opts);

%% Plot convergence figure
if isfield(sink_info, 'err_hist')
    fh_conv = figure('Color', 'w', 'Position', [100 100 900 450], 'Visible', 'off');
    semilogy(sink_info.err_hist(:,4), '-b', 'LineWidth', 1.5); hold on;
    semilogy(sink_info.err_hist(:,5), '-r', 'LineWidth', 1.5);
    semilogy(sink_info.err_hist(:,6), '-g', 'LineWidth', 1.5);
    semilogy(sink_info.err_hist(:,7), '-k', 'LineWidth', 2);
    legend('S1 err', 'VIX err', 'S2 err', 'DS/DL err', 'Location', 'best');
    xlabel('Iteration');
    ylabel('Max relative error');
    title('Sinkhorn convergence');
    grid on;
    exportgraphics(fh_conv, './figures/guyon_v5_sinkhorn_convergence.png', 'Resolution', 300);
    close(fh_conv);
end

%% post calibration plots
% trying to replicate guyon 9.x figures

market_info = struct();
market_info.F1 = F1;
market_info.F2 = F2;
market_info.F12 = F12;
market_info.Fvix_dec = Fvix_dec;
market_info.delta = delta;
market_info.T_val = T_val;
market_info.T2_val = T2_val;
market_info.K1 = K1_sink;
market_info.C1 = C1_sink;
market_info.Kv = Kv_sink;
market_info.Cv = Cv_sink;
market_info.K2 = K2_sink;
market_info.C2 = C2_sink;
market_info.t_snap = t_snap;

plot_opts = struct();
plot_opts.save_dir = './figures';
plot_opts.visible = 'off';
plot_opts.fig_format = 'png';
plot_opts.dpi = 300;
plot_opts.fig_prefix = 'guyon_v5';

results = plot_post_calibration(theta_params, sink_info, G, market_info, plot_opts);

%% final diagnostic
fprintf('\nFinal diagnostic: \n');
fprintf('SPX T1 VS (market): %.6f (VIX=%.2f%%)\n', VS1_mkt, 100 * sqrt(VS1_mkt));
fprintf('SPX T2 VS (market): %.6f (VIX=%.2f%%)\n', VS2_mkt, 100 * sqrt(VS2_mkt));
fprintf('VS spread (market): %.6f\n', VS_spread);
fprintf('E[VIX^2] (replic): %.6f\n', E_VIXsq_mkt);

E1L = log_contract_moment_from_density(xgrid_s1, mu1, T_val, F1);
E2L = log_contract_moment_from_density(xgrid_s2, mu2, T2_val, F2);

fprintf('E2[L]-E1[L]: %.6f\n', E2L - E1L);
fprintf('Consistency gap: %.6e\n', E_VIXsq_mkt - (E2L - E1L));