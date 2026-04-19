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

% SPX_Opt_Interpolated = interpolate_spx_variance(SPX_Opt);
spxInterpolated = readtable('./data/SPXoptions_T1_interpoladas.xlsx');

%% cut from the data to test
t_snap    = datetime('2021-11-19 15:45:00', 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
vix_snap = VIX_Opt(VIX_Opt.t == t_snap, :);

available_tau = unique(vix_snap.tau_d);

% Select the earliest maturity that is at least 14 days out
valid_tau = available_tau(available_tau >= 14);
if isempty(valid_tau)
    error('No VIX option maturities found with at least 14 days to expiry from %s', string(t_snap));
end

tau_T_vix = 33;
tau_T_spx = 33; % S1 = VIX_t
tau_T2    = 63; 

S1_slice = spxInterpolated(spxInterpolated.taud == tau_T_spx, :);
S2_slice = spxInterpolated(spxInterpolated.taud == tau_T2, :);

VIX_slice = VIX_Opt(VIX_Opt.t == t_snap & VIX_Opt.tau_d == tau_T_vix, :);
VIX_fut_row = VIX_Fut(VIX_Fut.t == t_snap & VIX_Fut.tau_d == tau_T_vix, :);

% S1
Kmkt_1    = S1_slice.K;
Vmarket_1 = S1_slice.O;
OptType_1 = cellstr(string(S1_slice.opt_type));

F_1  = S1_slice.F(1);
DF_1 = S1_slice.P(1);
T_1  = S1_slice.tau(1);
S0_1 = S1_slice.S(1);
q_1  = S1_slice.q(1);

% S2
Kmkt_2    = S2_slice.K;
Vmarket_2 = S2_slice.O;
OptType_2 = cellstr(string(S2_slice.opt_type));

F_2  = S2_slice.F(1);
DF_2 = S2_slice.P(1);
T_2  = S2_slice.tau(1);
S0_2 = S2_slice.S(1);
q_2  = S2_slice.q(1);

% VIX 
VIX_calls = VIX_slice(strcmpi(string(VIX_slice.opt_type), 'c'), :);
VIX_calls = sortrows(VIX_calls, 'K');
VIX_calls = VIX_calls(isfinite(VIX_calls.mid) & VIX_calls.mid > 0, :);

Kmkt_vix    = VIX_calls.K;
Vmarket_vix = VIX_calls.mid;                         
OptType_vix = repmat({'c'}, height(VIX_calls), 1);  

T_vix  = VIX_calls.tau(1);
DF_vix = VIX_calls.P(1);
Fvix   = VIX_fut_row.mid(1);

fprintf('Number of Strikes:\n');
fprintf('  SPX T1 S = %d\n', numel(Kmkt_1));
fprintf('  VIX S    = %d\n', numel(Kmkt_vix));
fprintf('  SPX T2 S = %d\n', numel(Kmkt_2));

%%
opts = struct();
opts.Nx = 1200;
opts.plotFigure = true;
opts.verbose = true;

% options for S1
opts_1 = struct();
opts_1.Nx            = 200;
opts_1.x_pad         = 3;
opts_1.spline_smooth = 5e-4;
opts_1.eps_floor     = 1e-14;
opts_1.weight_type   = 'abs';
opts_1.plotFigure    = true;
opts_1.figDir        = 'figures';
opts_1.figName       = 'spx_smile_S1';
opts_1.verbose       = true;

% options for S2
opts_2 = struct();
opts_2.Nx            = 200;
opts_2.x_pad         = 3;
opts_2.spline_smooth = 5e-4;
opts_2.eps_floor     = 1e-14;
opts_2.weight_type   = 'abs';
opts_2.plotFigure    = true;
opts_2.figDir        = 'figures';
opts_2.figName       = 'spx_smile_S2';
opts_2.verbose       = true;

[xgrid_1, q_init_1, q_opt_1, Cfit_1, iv_mkt_1, iv_fit_1, info_1] = ...
    plot_spx_smile_fmincon_density(Kmkt_1, Vmarket_1, OptType_1, ...
                                   F_1, DF_1, T_1, S0_1, q_1, opts_1);

[xgrid_2, q_init_2, q_opt_2, Cfit_2, iv_mkt_2, iv_fit_2, info_2] = ...
    plot_spx_smile_fmincon_density(Kmkt_2, Vmarket_2, OptType_2, ...
                                   F_2, DF_2, T_2, S0_2, q_2, opts_2);

%%
optsVIX = struct();
%%%%optsVIX.Nx = 1200;                          % density grid nodes
optsVIX.Nx = 200;                          % density grid nodes
optsVIX.x_pad = 3;                          % grid padding factor
optsVIX.spline_smooth = 5e-4;               % csaps smoothing for BL step
optsVIX.eps_floor = 1e-14;                  % floor for C'' before normalization
optsVIX.plotFigure = true;                  % save and show plots
optsVIX.weight_type = 'rel';                % objective weighting: 'rel' or 'abs'
optsVIX.verbose = true;                     % print diagnostics
optsVIX.savePlotsTo = fullfile('figures', 'vix_smile.png');

[xgrid_vix, q_init_vix, q_opt_vix, C_fit_vix, iv_mkt_vix, iv_fit_vix, info_vix] = ...
    plot_vix_smile_fmincon_density(Kmkt_vix, Vmarket_vix, OptType_vix, ...
                                   Fvix, DF_vix, T_vix, optsVIX);

%% Joint (Prior construction)
% EDITED HERE: prior construction aligned with the Guyon methodology summary.

optsPrior = struct();
optsPrior.alpha   = 1e-4;
optsPrior.nS1     = 65;
optsPrior.nV      = 65;
optsPrior.nZ      = 31;
optsPrior.verbose = true;

prior = build_guyon_prior_from_marginals( ...
    xgrid_1,           q_opt_1, ... 
    xgrid_vix / 100,   q_opt_vix * 100, ...
    F_1, F_2, T_1, T_2, optsPrior);   

%%  Define base targets
% EDITED HERE: target handling keeps valid quotes and only trims by grid support.
targets = struct();
targets.F1 = F_1;
targets.FV = (Fvix / 100);
targets.K1 = Kmkt_1(:);
targets.C1 = mixed_to_undisc_calls(Kmkt_1, Vmarket_1, OptType_1, F_1, DF_1);
targets.KV = Kmkt_vix(:) / 100;
targets.CV = (Vmarket_vix(:) ./ DF_vix) / 100;
targets.K2 = Kmkt_2(:);
targets.C2 = mixed_to_undisc_calls(Kmkt_2, Vmarket_2, OptType_2, F_2, DF_2);

% Remove invalid quotes early; keep the admissible tail and only let the
% paper-style grid truncation control the effective support.
keepV = isfinite(targets.KV) & isfinite(targets.CV) & targets.CV > 0;
targets.KV = targets.KV(keepV);
targets.CV = targets.CV(keepV);

%% 2. Filter targets based on Grid Bounds
fprintf('\n--- Grid Bounds Check ---\n');
v_max = prior.meta.v_hi; 
fprintf('Max V grid value (v_hi): %.4f | Max VIX target: %.4f\n', v_max, max(targets.KV));
keepV_bounds = targets.KV < (v_max * 0.99);
if any(~keepV_bounds)
    fprintf('Dropping %d VIX target(s) that exceed the grid bounds.\n', sum(~keepV_bounds));
    targets.KV = targets.KV(keepV_bounds);
    targets.CV = targets.CV(keepV_bounds);
end

s1_max = prior.meta.s1_hi;
fprintf('Max S1 grid value:       %.4f | Max S1 target:  %.4f\n', s1_max, max(targets.K1));
keep1_bounds = targets.K1 < (s1_max * 0.99);
if any(~keep1_bounds)
    fprintf('Dropping %d SPX T1 target(s) that exceed the grid bounds.\n', sum(~keep1_bounds));
    targets.K1 = targets.K1(keep1_bounds);
    targets.C1 = targets.C1(keep1_bounds);
end

s2_max = max(prior.s2_grid(:));
fprintf('Max S2 grid value:       %.4f | Max S2 target:  %.4f\n', s2_max, max(targets.K2));
keep2_bounds = targets.K2 < (s2_max * 0.99);
if any(~keep2_bounds)
    fprintf('Dropping %d SPX T2 target(s) that exceed the grid bounds.\n', sum(~keep2_bounds));
    targets.K2 = targets.K2(keep2_bounds);
    targets.C2 = targets.C2(keep2_bounds);
end

%% 3. Build theta0 USING the filtered targets
theta0 = struct();
theta0.c      = 0;
theta0.dS0    = 0;
theta0.dV0    = 0;
theta0.K1     = targets.K1;
theta0.a1     = zeros(size(targets.K1)); % Perfectly synced!
theta0.KV     = targets.KV;
theta0.aV     = zeros(size(targets.KV)); % Perfectly synced!
theta0.K2     = targets.K2;
theta0.a2     = zeros(size(targets.K2)); % Perfectly synced!
theta0.DeltaS = zeros(numel(prior.s1_grid), numel(prior.v_grid));
theta0.DeltaL = zeros(numel(prior.s1_grid), numel(prior.v_grid));

%% 4. Sinkhorn driver
% EDITED HERE: outer Sinkhorn driver uses the updated joint methodology implementation.
optsRun = struct();
optsRun.max_iter = 300;
optsRun.verbose = true;
optsRun.store_history = true;
optsRun.tol_F1 = 1e-6;
optsRun.tol_FV = 1e-6;
optsRun.tol_C1 = 1e-6;
optsRun.tol_CV = 1e-6;
optsRun.tol_C2 = 1e-6;
optsRun.tol_DS = 1e-6;
optsRun.tol_DL = 1e-6;
optsRun.step_opts = struct();
optsRun.step_opts.verbose = true;
optsRun.step_opts.delta_damping = 1;

[theta_star, run_info] = run_guyon_joint_calibration(prior, theta0, targets, optsRun);


%% Diagnostics dashboard (IN NORMALIZED SPACE)
spx1Diag = struct();
spx1Diag.label         = 'SPX T1 (Normalized)';
spx1Diag.Kmkt          = Kmkt_1(:);
spx1Diag.Vmarket_disc  = Vmarket_1(:);
spx1Diag.DF            = DF_1;
spx1Diag.T             = T_1;
spx1Diag.S0            = S0_1;
spx1Diag.q             = q_1;
spx1Diag.iv_mkt        = iv_mkt_1(:);
spx1Diag.iv_fit        = iv_fit_1(:);
spx1Diag.C_fit_undisc  = Cfit_1(:);
spx1Diag.C_market_undisc = mixed_to_undisc_calls(Kmkt_1, Vmarket_1, OptType_1, F_1, DF_1);

vixDiag = struct();
vixDiag.label          = 'VIX T1 (Volatility)';
vixDiag.Kmkt           = Kmkt_vix(:) / 100;
vixDiag.Vmarket_disc   = Vmarket_vix(:) / 100;
vixDiag.DF             = DF_vix;
vixDiag.T              = T_vix;
vixDiag.F              = Fvix / 100;
vixDiag.iv_mkt         = iv_mkt_vix(:);
vixDiag.iv_fit         = iv_fit_vix(:);
vixDiag.C_fit_undisc   = C_fit_vix(:) / 100;

spx2Diag = struct();
spx2Diag.label         = 'SPX T2 (Normalized)';
spx2Diag.Kmkt          = Kmkt_2(:);
spx2Diag.Vmarket_disc  = Vmarket_2(:);
spx2Diag.DF            = DF_2;
spx2Diag.T             = T_2;
spx2Diag.S0            = S0_2;
spx2Diag.q             = q_2;
spx2Diag.iv_mkt        = iv_mkt_2(:);
spx2Diag.iv_fit        = iv_fit_2(:);
spx2Diag.C_fit_undisc  = Cfit_2(:);
spx2Diag.C_market_undisc = mixed_to_undisc_calls(Kmkt_2, Vmarket_2, OptType_2, F_2, DF_2);

optsDiag = struct();
optsDiag.figDir = 'figures';
optsDiag.figName = 'guyon_joint_diagnostics';
optsDiag.historyName = 'guyon_joint_convergence';
optsDiag.plotHistory = true;
optsDiag.visible = 'off';
optsDiag.savePNG = true;

diag = plot_guyon_calibration_diagnostics( ...
    prior, theta_star, spx1Diag, vixDiag, spx2Diag, optsDiag, run_info);

fprintf('\nDiagnostics summary (Normalized):\n');
fprintf('  max |S1 joint call error| = %.6e\n', diag.max_abs_C1_joint);
fprintf('  max |VIX joint call error| = %.6e\n', diag.max_abs_CV_joint);
fprintf('  max |S2 joint call error| = %.6e\n', diag.max_abs_C2_joint);
fprintf('  max |martingale residual| = %.6e\n', diag.max_abs_martingale);
fprintf('  max |consistency residual| = %.6e\n', diag.max_abs_consistency);

function C_undisc = mixed_to_undisc_calls(K, Vdisc, optType, F, DF)
    K = K(:);
    Vdisc = Vdisc(:);
    optType = cellstr(string(optType(:)));

    C_undisc = nan(size(K));
    for ii = 1:numel(K)
        if ~isfinite(K(ii)) || ~isfinite(Vdisc(ii)) || Vdisc(ii) < 0
            continue;
        end

        if strcmpi(optType{ii}, 'c')
            C_undisc(ii) = Vdisc(ii) / DF;
        elseif strcmpi(optType{ii}, 'p')
            C_undisc(ii) = Vdisc(ii) / DF + (F - K(ii));
        else
            error('Unknown option type at index %d: %s', ii, optType{ii});
        end
    end
end
