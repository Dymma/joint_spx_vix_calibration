% Main pipeline to run the joint spx/vix calibration

clear; clc; close all;

restoredefaultpath;

addpath(genpath('src'));

%% Define the experiment we want to make

% Run controls (env-driven so they survive the `clear` above; all optional):
%   SNAP_DATE     = 'yyyy-MM-dd HH:mm:ss' snapshot to calibrate (default
%                   2018-08-01 15:45:00). Must be eligible in
%                   MarketData.EligibleSnapshots. For ALL eligible dates at once
%                   use batch_run_all.m instead of this single-date script.
%   PRIOR_VARIANT = 'floor' (default; build_guyon_prior_tailaware with a v_lo
%                   floor that removes the degenerate near-zero-vol cells that
%                   leave the consistency dual DeltaL unidentified) | 'nofloor'
%                   (build_guyon_prior_from_marginals, no floor).
%   MAX_ITER      = outer-iteration budget (default 500).
snap_str = getenv('SNAP_DATE');
if isempty(snap_str), snap_str = '2018-08-01 15:45:00'; end
t_snap = datetime(snap_str, 'InputFormat', 'yyyy-MM-dd HH:mm:ss');

prior_variant = getenv('PRIOR_VARIANT');
if isempty(prior_variant), prior_variant = 'floor'; end
useVloFloor = strcmpi(prior_variant, 'floor');

max_iter_env = str2double(getenv('MAX_ITER'));
if ~isfinite(max_iter_env) || max_iter_env < 1, max_iter_env = 500; end

exp_name = [datestr(t_snap, 'yyyy_mm_dd') '_' lower(prior_variant)];
exp_root = 'exps';
exp_dir = fullfile(exp_root, exp_name);
if ~exist(exp_root, 'dir')
    mkdir(exp_root);
end
if ~exist(exp_dir, 'dir')
    mkdir(exp_dir);
end

%% load data
load('data/AllData.mat', 'MarketData');

SPX_Opt = MarketData.SPX_Opt;
VIX_Opt = MarketData.VIX_Opt;
VIX_Fut = MarketData.VIX_Fut;

% Confirm this snapshot is eligible per the eligibility table built by
% the import script. The eligibility table fixes (tau_T_vix, tau_T_spx,
% tau_T2) and we re-use those rather than re-discovering the VIX maturity.
elig_row = MarketData.EligibleSnapshots( ...
    MarketData.EligibleSnapshots.t == t_snap & ...
    MarketData.EligibleSnapshots.is_eligible, :);
if isempty(elig_row)
    error(['No eligible snapshot for %s. Re-run data/ImportData_Script.m ' ...
           'and confirm the date appears in MarketData.EligibleSnapshots ' ...
           'with is_eligible = 1.'], string(t_snap));
end
tau_T_vix = double(elig_row.tau_T_vix(1));
tau_T_spx = double(elig_row.tau_T_spx(1));
tau_T2    = double(elig_row.tau_T2(1));

% Build the SPX T1 and T2 target slices via methodology-aligned
% maturity interpolation (linear in total variance, Carr-Madan-consistent).
% This replaces the snapshot-specific Excel-interpolation that only
% covered 2021-11-19; the new path works for any eligible date and uses
% the same numerics that the consistency_checks script uses.
spx_day = SPX_Opt(SPX_Opt.t == t_snap, :);
[S1_slice, S1_interp_info] = build_spx_target_slice(spx_day, tau_T_spx, 10);
[S2_slice, S2_interp_info] = build_spx_target_slice(spx_day, tau_T2,    10);

if isempty(S1_slice)
    error('Could not build SPX T1 target slice at tau=%d for %s.', tau_T_spx, string(t_snap));
end
if isempty(S2_slice)
    error('Could not build SPX T2 target slice at tau=%d for %s.', tau_T2, string(t_snap));
end
fprintf('SPX T1 slice: %d rows (source=%s, tau_lo=%g, tau_hi=%g)\n', ...
    height(S1_slice), S1_interp_info.source, S1_interp_info.tau_lo, S1_interp_info.tau_hi);
fprintf('SPX T2 slice: %d rows (source=%s, tau_lo=%g, tau_hi=%g)\n', ...
    height(S2_slice), S2_interp_info.source, S2_interp_info.tau_lo, S2_interp_info.tau_hi);

VIX_slice = VIX_Opt(VIX_Opt.t == t_snap & VIX_Opt.tau_d == tau_T_vix, :);
VIX_fut_row = VIX_Fut(VIX_Fut.t == t_snap & VIX_Fut.tau_d == tau_T_vix, :);

if isempty(VIX_slice) || isempty(VIX_fut_row)
    error('Missing VIX option or future data at tau=%d for %s.', tau_T_vix, string(t_snap));
end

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

fprintf('Automatic maturity selection:\n');
fprintf('  tau_T_vix = %d (earliest VIX maturity >= 14 days)\n', tau_T_vix);
fprintf('  tau_T_spx = %d (%s SPX slice)\n', tau_T_spx, char(S1_interp_info.source));
if strcmp(S1_interp_info.source, "interpolated")
    fprintf('    SPX T1 bracketing taus: %d, %d\n', S1_interp_info.tau_lo, S1_interp_info.tau_hi);
end
fprintf('  tau_T2    = %d (%s SPX slice)\n', tau_T2, char(S2_interp_info.source));
if strcmp(S2_interp_info.source, "interpolated")
    fprintf('    SPX T2 bracketing taus: %d, %d\n', S2_interp_info.tau_lo, S2_interp_info.tau_hi);
end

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
opts_1.figDir        = exp_dir;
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
opts_2.figDir        = exp_dir;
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
optsVIX.x_pad = 3;                          % grid padding; wider dx tightens q<=1/dx bound -> proper right tail
optsVIX.xmax_cap = 200;                     % cap BL grid at 200 VIX points (200% VIX)
optsVIX.spline_smooth = 5e-4;               % csaps smoothing for BL step
optsVIX.eps_floor = 1e-14;                  % floor for C'' before normalization
optsVIX.plotFigure = true;                  % save and show plots
optsVIX.weight_type = 'rel';                % objective weighting: 'rel' or 'abs'
optsVIX.verbose = true;                     % print diagnostics
optsVIX.savePlotsTo = fullfile(exp_dir, 'vix_smile.png');

[xgrid_vix, q_init_vix, q_opt_vix, C_fit_vix, iv_mkt_vix, iv_fit_vix, info_vix] = ...
    plot_vix_smile_fmincon_density(Kmkt_vix, Vmarket_vix, OptType_vix, ...
                                   Fvix, DF_vix, T_vix, optsVIX);

%% Marginal consistency diagnostics (reported, not enforced)
EV_from_vix = trapz(xgrid_vix, (xgrid_vix / 100) .* q_opt_vix);
EV2_from_vix = trapz(xgrid_vix, (xgrid_vix / 100).^2 .* q_opt_vix);
EL_gap_from_spx = fitted_forward_log_contract_gap(xgrid_1, q_opt_1, xgrid_2, q_opt_2, F_2 / F_1, T_2 - T_1);

fprintf('\n--- Marginal Consistency Check ---\n');
fprintf('E[V] from fitted VIX marginal          = %.8f | VIX future target = %.8f\n', ...
    EV_from_vix, Fvix / 100);
fprintf('E[V^2] from fitted VIX marginal        = %.8f\n', EV2_from_vix);
fprintf('E[L(S2/(F12*S1))] from SPX marginals   = %.8f\n', EL_gap_from_spx);
fprintf('Consistency gap (VIX - SPX)            = %.8e\n', EV2_from_vix - EL_gap_from_spx);

% Full-marginal diagnostic: this shows how far the raw fitted VIX marginal
% would need to move to match the SPX-implied log-contract moment. The
% finite target construction below repeats the check on the selected strike
% set and may use a consistency-adjusted VIX target smile if enabled.
[q_vix_joint, vix_joint_info] = tilt_density_to_moments( ...
    xgrid_vix, q_opt_vix, Fvix / 100, EL_gap_from_spx);

EV_joint  = trapz(xgrid_vix, (xgrid_vix / 100) .* q_vix_joint);
EV2_joint = trapz(xgrid_vix, (xgrid_vix / 100).^2 .* q_vix_joint);

fprintf('\n--- Full-Marginal Consistency VIX Tilt Diagnostic ---\n');
fprintf('Tilt solver success                    = %d\n', vix_joint_info.success);
fprintf('Tilted E[V]                            = %.8f\n', EV_joint);
fprintf('Tilted E[V^2]                          = %.8f\n', EV2_joint);
fprintf('Post-tilt gap (VIX - SPX)              = %.8e\n', EV2_joint - EL_gap_from_spx);

%% Joint (Prior construction)

optsPrior = struct();
optsPrior.alpha   = 1e-3;
optsPrior.nS1     = 45;
optsPrior.nV      = 45;
optsPrior.nZ      = 25;   % Methodology (Bourgey-Guyon 2024 Remark 2): narrower Hermite range reduces ΔL exponential saturation.
optsPrior.verbose = true;

targetCfg = struct();
targetCfg.spx_strike_step = 200;  % Phase 4 setting: coarser SPX grid.
targetCfg.max_spx_targets = 9;    % Phase 4 setting: sparse SPX target set.
targetCfg.vix_use_even_or_5_strikes = true;
targetCfg.vix_strike_step = NaN;
targetCfg.vix_max_strike = 35;    % Phase 4 setting: drop deep-OTM VIX calls (~zero market price, ΔL saturation source).
targetCfg.max_vix_targets = 8;    % Phase 4 setting: sparse VIX target set.
targetCfg.vix_include_lowest_above_future = true;
targetCfg.consistency_tol_rel = 1e-2;   % relative tolerance |LHS-RHS|/RHS, reporting only (consistency is checked, not enforced)

targets = build_methodology_target_set( ...
    Kmkt_1, Vmarket_1, OptType_1, F_1, DF_1, ...
    Kmkt_vix, Vmarket_vix, Fvix, DF_vix, ...
    Kmkt_2, Vmarket_2, OptType_2, F_2, DF_2, targetCfg);

targets.finite_consistency_raw = finite_consistency_from_targets(targets, F_1, F_2, Fvix / 100, T_2 - T_1);
fprintf('\n--- Finite Target Consistency Check (raw selected targets) ---\n');
print_finite_consistency(targets.finite_consistency_raw);

% Model-free consistency: the TRUE eq-(39) basis from raw OTM option prices,
% with NO density fit, tail extrapolation, or finite-strike replication. The
% finite check above is biased by all three (smile-fit left-tail + coarse
% wing quadrature) and on this date even flips the sign of the gap, so this
% is the number to report. eq-(39): (X2-X1)/delta == E[V^2].
mf_spx1 = struct('K', Kmkt_1(:), 'o', Vmarket_1(:), 'type', {OptType_1(:)}, 'F', F_1, 'DF', DF_1);
mf_spx2 = struct('K', Kmkt_2(:), 'o', Vmarket_2(:), 'type', {OptType_2(:)}, 'F', F_2, 'DF', DF_2);
mf_vix  = struct('K', VIX_slice.K(:) / 100, 'o', VIX_slice.mid(:) / 100, ...
                 'type', {cellstr(string(VIX_slice.opt_type(:)))}, 'F', Fvix / 100, 'DF', DF_vix);
targets.modelfree_consistency = modelfree_consistency_check(mf_spx1, mf_spx2, mf_vix, T_1, T_2);
mf = targets.modelfree_consistency;
fprintf('\n--- Model-Free Consistency Check (raw OTM prices, no density fit) ---\n');
fprintf('  SPX fwd var [T1,T2] (LHS)     = %.8f\n', mf.spx_fwd_var);
fprintf('  VIX E[V^2]          (RHS)     = %.8f  (Fvix^2 = %.8f)\n', mf.EV2, mf.Fvix2);
fprintf('  eq-39 rel error (LHS-RHS)/RHS = %+.4f%%   [finite check reported %+.4f%%]\n', ...
    100*mf.rel_error, 100*targets.finite_consistency_raw.rel_error);

% Finite consistency is reported but NOT enforced: the joint calibration
% uses the raw fitted VIX marginal and the raw selected VIX targets. Any
% eq-39 inconsistency is left in place (to be treated separately).
q_vix_for_joint = q_opt_vix;

if useVloFloor
    % Tail-aware V-grid: floor v_lo to remove the near-zero-vol cells where the
    % S2 bridge is a point mass and the consistency dual DeltaL is unidentified.
    % IMPORTANT: this is the ONLY change vs the working unfloored config. We keep
    % alpha_v = alpha so the UPPER V bound stays at the 1-alpha quantile (~0.68 on
    % this date); the deep SPX put wing is fattened by high-vol-of-vol states, so
    % an aggressive v_hi cap (e.g. 1.3*max VIX strike = 0.55) starves them and
    % DEEPENS the put-wing belly. v_hi_cap is left only as a guard against the
    % fabricated ~126% VIX tail.
    vmin_strike = min(Kmkt_vix) / 100;
    optsPrior.alpha_s1   = optsPrior.alpha;
    optsPrior.alpha_v    = optsPrior.alpha;     % keep wide upper V tail (do NOT shrink to 1e-5)
    optsPrior.v_hi_cap   = 1.5;                  % non-binding guard only
    optsPrior.v_lo_floor = 0.50 * vmin_strike;   % remove ONLY degenerate near-zero-vol cells
    fprintf('Prior variant = FLOOR | v_lo_floor=%.4f v_hi_cap=%.4f alpha_v=%.0e (only change vs nofloor = v_lo floor)\n', ...
        optsPrior.v_lo_floor, optsPrior.v_hi_cap, optsPrior.alpha_v);
    prior = build_guyon_prior_tailaware( ...
        xgrid_1,           q_opt_1, ...
        xgrid_vix / 100,   q_vix_for_joint * 100, ...
        F_1, F_2, T_1, T_2, optsPrior);
else
    fprintf('Prior variant = NOFLOOR | build_guyon_prior_from_marginals, alpha=%.0e (current behaviour)\n', ...
        optsPrior.alpha);
    prior = build_guyon_prior_from_marginals( ...
        xgrid_1,           q_opt_1, ...
        xgrid_vix / 100,   q_vix_for_joint * 100, ...
        F_1, F_2, T_1, T_2, optsPrior);
end

%% Filter targets based on Grid Bounds
fprintf('\n--- Grid Bounds Check ---\n');
v_max = prior.meta.v_hi;
fprintf('Max V grid value (v_hi): %.4f | Max VIX target: %.4f\n', v_max, max(targets.KV));
keepV_bounds = targets.KV < (v_max * 0.99);
if any(~keepV_bounds)
    fprintf('Dropping %d VIX target(s) that exceed the grid bounds.\n', sum(~keepV_bounds));
    targets.KV = targets.KV(keepV_bounds);
    targets.CV = targets.CV(keepV_bounds);
end

s1_min = prior.meta.s1_lo;
s1_max = prior.meta.s1_hi;
fprintf('S1 grid range:           [%.4f, %.4f] | S1 target range: [%.4f, %.4f]\n', ...
    s1_min, s1_max, min(targets.K1), max(targets.K1));
keep1_bounds = (strcmpi(targets.Type1, 'c') & targets.K1 < (s1_max * 0.99)) | ...
               (strcmpi(targets.Type1, 'p') & targets.K1 > (s1_min * 1.01));
if any(~keep1_bounds)
    fprintf('Dropping %d SPX T1 target(s) outside the usable grid bounds.\n', sum(~keep1_bounds));
    targets.K1 = targets.K1(keep1_bounds);
    targets.C1 = targets.C1(keep1_bounds);
    targets.Type1 = targets.Type1(keep1_bounds);
end

s2_min = min(prior.s2_grid(:));
s2_max = max(prior.s2_grid(:));
fprintf('S2 grid range:           [%.4f, %.4f] | S2 target range: [%.4f, %.4f]\n', ...
    s2_min, s2_max, min(targets.K2), max(targets.K2));
keep2_bounds = (strcmpi(targets.Type2, 'c') & targets.K2 < (s2_max * 0.99)) | ...
               (strcmpi(targets.Type2, 'p') & targets.K2 > (s2_min * 1.01));
if any(~keep2_bounds)
    fprintf('Dropping %d SPX T2 target(s) outside the usable grid bounds.\n', sum(~keep2_bounds));
    targets.K2 = targets.K2(keep2_bounds);
    targets.C2 = targets.C2(keep2_bounds);
    targets.Type2 = targets.Type2(keep2_bounds);
end

fprintf('SPX target payoff basis:\n');
fprintf('  S1 puts/calls = %d/%d\n', sum(strcmpi(targets.Type1, 'p')), sum(strcmpi(targets.Type1, 'c')));
fprintf('  S2 puts/calls = %d/%d\n', sum(strcmpi(targets.Type2, 'p')), sum(strcmpi(targets.Type2, 'c')));

targets.finite_consistency_final = finite_consistency_from_targets(targets, F_1, F_2, Fvix / 100, T_2 - T_1);
fprintf('\n--- Finite Target Consistency Check (final bounded targets) ---\n');
print_finite_consistency(targets.finite_consistency_final);
if abs(targets.finite_consistency_final.rel_error) > targetCfg.consistency_tol_rel
    warning('Final selected targets still violate relative finite consistency tolerance %.3g%% (actual %.3g%%).', ...
        targetCfg.consistency_tol_rel * 100, abs(targets.finite_consistency_final.rel_error) * 100);
end

%% Build theta0 USING the filtered targets
theta0 = struct();
theta0.c      = 0;
theta0.dS0    = 0;
theta0.dV0    = 0;
theta0.K1     = targets.K1;
theta0.Type1  = targets.Type1;
theta0.a1     = zeros(size(targets.K1));
theta0.KV     = targets.KV;
theta0.aV     = zeros(size(targets.KV));
theta0.K2     = targets.K2;
theta0.Type2  = targets.Type2;
theta0.a2     = zeros(size(targets.K2));
theta0.DeltaS = zeros(numel(prior.s1_grid), numel(prior.v_grid));
theta0.DeltaL = zeros(numel(prior.s1_grid), numel(prior.v_grid));

initial_audit = audit_guyon_target_residuals(prior, theta0, targets);
fprintf('\n--- Initial Discrete Prior Target Audit ---\n');
fprintf('  normalized mass residual = %.6e\n', initial_audit.mass_residual);
fprintf('  |F1 residual|            = %.6e\n', initial_audit.abs_F1);
fprintf('  |FV residual|            = %.6e\n', initial_audit.abs_FV);
fprintf('  max |C1 residual|        = %.6e\n', initial_audit.max_abs_C1);
fprintf('  max |CV residual|        = %.6e\n', initial_audit.max_abs_CV);
fprintf('  max |C2 residual|        = %.6e\n', initial_audit.max_abs_C2);
fprintf('  max |PhiDeltaS|          = %.6e\n', initial_audit.max_abs_DS);
fprintf('  max |PhiDeltaL|          = %.6e\n', initial_audit.max_abs_DL);

%% 4. Sinkhorn driver
optsRun = struct();
optsRun.max_iter = max_iter_env;
optsRun.verbose = true;
optsRun.store_history = true;
optsRun.tol_mass = 1e-6;
optsRun.tol_F1 = 1e-6;
optsRun.tol_FV = 1e-6;
optsRun.tol_C1 = 1e-6;
optsRun.tol_CV = 1e-6;
optsRun.tol_C2 = 1e-6;
optsRun.tol_DS = 1e-6;
optsRun.tol_DL = 1e-6;
% Practical convergence: arbitrage/consistency at 1e-4; price legs (F1,C1,C2 /
% FV,CV) within half the bid-ask spread (SPX 0.25, VIX 0.05). The strict 1e-6
% rule is unreachable for the quadrature-limited price marginals.
optsRun.use_practical_convergence = true;
optsRun.tol_arb        = 1e-4;
optsRun.halfspread_spx = 0.25;
optsRun.halfspread_vix = 0.05;
optsRun.step_opts = struct();
optsRun.step_opts.verbose = true;
optsRun.step_opts.delta_damping = 1;
optsRun.step_opts.delta_backtrack_max = 12;
optsRun.step_opts.delta_step_cap = Inf;   % Methodology-correct (Vidal Nunes Remark 3 step 7): pure LM, no cap.
optsRun.step_opts.final_c_normalization = true;  % Phase 4 setting: keep joint mass = 1 at end of every outer iter (prevents drift).
optsRun.step_opts.scalar_damping = 1.0;   % UNDAMPED (Guyon pure Sinkhorn): full coordinate steps for ~100-iter convergence.
optsRun.step_opts.dS0_damping    = 1.0;   % linear payoff: full step is safe
optsRun.step_opts.dV0_damping    = 1.0;   % linear payoff: full step is safe
optsRun.step_opts.a1_damping     = 1.0;   % UNDAMPED (was 0.5 Phase-4)
optsRun.step_opts.aV_damping     = 1.0;   % UNDAMPED (was 0.5 Phase-4)
optsRun.step_opts.a2_damping     = 1.0;   % UNDAMPED (was 0.5 Phase-4): full S2 dual step
optsRun.step_opts.final_marginal_sweeps = 5;     % Phase 4 setting: re-close S1/V scalars after each Delta solve.
optsRun.step_opts.fzero_tol = 1e-12;
optsRun.step_opts.root_max_expand = 40;
optsRun.step_opts.root_init_step = 1;
optsRun.step_opts.lm_use_lsqnonlin = true;
optsRun.step_opts.lm_tol = 1e-12;
optsRun.step_opts.lm_maxit = 250;

[theta_star, run_info] = run_guyon_joint_calibration(prior, theta0, targets, optsRun);


%% Diagnostics dashboard
spx1Diag = struct();
spx1Diag.label         = 'SPX T1';
spx1Diag.Kmkt          = Kmkt_1(:);
spx1Diag.Vmarket_disc  = Vmarket_1(:);
spx1Diag.DF            = DF_1;
spx1Diag.T             = T_1;
spx1Diag.F             = F_1;
spx1Diag.S0            = S0_1;
spx1Diag.q             = q_1;
spx1Diag.iv_mkt        = iv_mkt_1(:);
spx1Diag.iv_fit        = iv_fit_1(:);
spx1Diag.C_fit_undisc  = Cfit_1(:);
spx1Diag.C_market_undisc = mixed_to_undisc_calls(Kmkt_1, Vmarket_1, OptType_1, F_1, DF_1);
spx1Diag.K_target = targets.K1(:);
spx1Diag.C_target_undisc = targets.C1(:);
spx1Diag.Type_target = targets.Type1(:);

vixDiag = struct();
vixDiag.label          = 'VIX';
vixDiag.Kmkt           = Kmkt_vix(:) / 100;
vixDiag.Vmarket_disc   = Vmarket_vix(:) / 100;
vixDiag.DF             = DF_vix;
vixDiag.T              = T_vix;
vixDiag.F              = Fvix / 100;
vixDiag.iv_mkt         = iv_mkt_vix(:);
vixDiag.iv_fit         = iv_fit_vix(:);
vixDiag.C_fit_undisc   = C_fit_vix(:) / 100;
vixDiag.K_target       = targets.KV(:);
vixDiag.C_target_undisc = targets.CV(:);
vixDiag.target_note    = 'consistency-adjusted finite VIX target';

spx2Diag = struct();
spx2Diag.label         = 'SPX T2';
spx2Diag.Kmkt          = Kmkt_2(:);
spx2Diag.Vmarket_disc  = Vmarket_2(:);
spx2Diag.DF            = DF_2;
spx2Diag.T             = T_2;
spx2Diag.F             = F_2;
spx2Diag.S0            = S0_2;
spx2Diag.q             = q_2;
spx2Diag.iv_mkt        = iv_mkt_2(:);
spx2Diag.iv_fit        = iv_fit_2(:);
spx2Diag.C_fit_undisc  = Cfit_2(:);
spx2Diag.C_market_undisc = mixed_to_undisc_calls(Kmkt_2, Vmarket_2, OptType_2, F_2, DF_2);
spx2Diag.K_target = targets.K2(:);
spx2Diag.C_target_undisc = targets.C2(:);
spx2Diag.Type_target = targets.Type2(:);

optsDiag = struct();
optsDiag.figDir = exp_dir;
optsDiag.figName = 'guyon_joint_diagnostics';
optsDiag.historyName = 'guyon_joint_convergence';
optsDiag.plotHistory = true;
optsDiag.visible = 'off';
optsDiag.savePNG = true;

diag = plot_guyon_calibration_diagnostics( ...
    prior, theta_star, spx1Diag, vixDiag, spx2Diag, optsDiag, run_info);

fprintf('\nDiagnostics summary (actual Sinkhorn targets):\n');
fprintf('  mass residual              = %.6e\n', diag.mass_residual);
fprintf('  max |S1 target option error| = %.6e\n', diag.max_abs_C1_joint);
fprintf('  max |VIX target call error| = %.6e\n', diag.max_abs_CV_joint);
fprintf('  max |S2 target option error| = %.6e\n', diag.max_abs_C2_joint);
fprintf('  max |S1 raw-market error|  = %.6e\n', diag.max_abs_C1_market);
fprintf('  max |VIX raw-market error| = %.6e\n', diag.max_abs_CV_market);
fprintf('  max |S2 raw-market error|  = %.6e\n', diag.max_abs_C2_market);
fprintf('  active max |martingale residual| = %.6e\n', diag.max_abs_martingale);
fprintf('  active max |consistency residual| = %.6e\n', diag.max_abs_consistency);
fprintf('  raw max |martingale residual| = %.6e\n', diag.max_abs_martingale_raw);
fprintf('  raw max |consistency residual| = %.6e\n', diag.max_abs_consistency_raw);

write_experiment_log( ...
    fullfile(exp_dir, 'logs.txt'), exp_name, t_snap, tau_T_vix, tau_T_spx, tau_T2, ...
    optsPrior, optsRun, run_info, prior, targets, diag, initial_audit);
write_consistency_check( ...
    fullfile(exp_dir, 'consistency_check.txt'), exp_name, t_snap, tau_T_vix, tau_T_spx, tau_T2, ...
    targets);
write_experiment_summary( ...
    fullfile(exp_dir, 'summary.txt'), exp_root, exp_name, t_snap, tau_T_vix, tau_T_spx, tau_T2, ...
    optsPrior, optsRun, run_info, prior, targets, diag);

%% Save run state for re-plotting (e.g. Guyon-strike figures)
save(fullfile(exp_dir, 'run_state.mat'), 'prior', 'theta_star', 'run_info', ...
     'spx1Diag', 'vixDiag', 'spx2Diag', 'targets', ...
     'xgrid_1', 'q_opt_1', 'xgrid_2', 'q_opt_2', 'xgrid_vix', 'q_opt_vix', ...
     'F_1', 'F_2', 'Fvix', 'DF_1', 'DF_2', 'DF_vix', ...
     'T_1', 'T_2', 'T_vix', 'S0_1', 'S0_2', 'q_1', 'q_2');

function write_experiment_log(log_path, exp_name, t_snap, tau_T_vix, tau_T_spx, tau_T2, ...
    optsPrior, optsRun, run_info, prior, targets, diag, initial_audit)

    fid = fopen(log_path, 'w');
    if fid == -1
        error('Could not open log file for writing: %s', log_path);
    end
    cleaner = onCleanup(@() fclose(fid));

    fprintf(fid, 'Experiment: %s\n', exp_name);
    fprintf(fid, 'Snapshot datetime: %s\n', char(t_snap));
    fprintf(fid, 'SPX/VIX maturity setup: tau_T_spx=%d, tau_T_vix=%d, tau_T2=%d\n', ...
        tau_T_spx, tau_T_vix, tau_T2);
    fprintf(fid, '\n');

    fprintf(fid, 'Prior configuration\n');
    fprintf(fid, '  alpha   = %.12g\n', optsPrior.alpha);
    fprintf(fid, '  nS1     = %d\n', optsPrior.nS1);
    fprintf(fid, '  nV      = %d\n', optsPrior.nV);
    fprintf(fid, '  nZ      = %d\n', optsPrior.nZ);
    fprintf(fid, '  delta   = %.12g\n', prior.delta);
    fprintf(fid, '  F12     = %.12g\n', prior.F12);
    fprintf(fid, '  s1_hi   = %.12g\n', prior.meta.s1_hi);
    fprintf(fid, '  v_hi    = %.12g\n', prior.meta.v_hi);
    fprintf(fid, '\n');

    fprintf(fid, 'Sinkhorn configuration\n');
    fprintf(fid, '  max_iter         = %d\n', optsRun.max_iter);
    fprintf(fid, '  tol_mass         = %.12g\n', optsRun.tol_mass);
    fprintf(fid, '  tol_F1           = %.12g\n', optsRun.tol_F1);
    fprintf(fid, '  tol_FV           = %.12g\n', optsRun.tol_FV);
    fprintf(fid, '  tol_C1           = %.12g\n', optsRun.tol_C1);
    fprintf(fid, '  tol_CV           = %.12g\n', optsRun.tol_CV);
    fprintf(fid, '  tol_C2           = %.12g\n', optsRun.tol_C2);
    fprintf(fid, '  tol_DS           = %.12g\n', optsRun.tol_DS);
    fprintf(fid, '  tol_DL           = %.12g\n', optsRun.tol_DL);
    fprintf(fid, '  delta_damping    = %.12g\n', optsRun.step_opts.delta_damping);
    fprintf(fid, '  delta_backtrack_max = %d\n', optsRun.step_opts.delta_backtrack_max);
    fprintf(fid, '  delta_step_cap   = %.12g\n', optsRun.step_opts.delta_step_cap);
    fprintf(fid, '  scalar_damping   = %.12g\n', optsRun.step_opts.scalar_damping);
    fprintf(fid, '  dS0_damping      = %.12g\n', optsRun.step_opts.dS0_damping);
    fprintf(fid, '  dV0_damping      = %.12g\n', optsRun.step_opts.dV0_damping);
    fprintf(fid, '  a1_damping       = %.12g\n', optsRun.step_opts.a1_damping);
    fprintf(fid, '  aV_damping       = %.12g\n', optsRun.step_opts.aV_damping);
    fprintf(fid, '  a2_damping       = %.12g\n', optsRun.step_opts.a2_damping);
    fprintf(fid, '  final_marginal_sweeps = %d\n', optsRun.step_opts.final_marginal_sweeps);
    fprintf(fid, '  final_c_normalization = %d\n', optsRun.step_opts.final_c_normalization);
    fprintf(fid, '  fzero_tol        = %.12g\n', optsRun.step_opts.fzero_tol);
    fprintf(fid, '  root_max_expand  = %d\n', optsRun.step_opts.root_max_expand);
    fprintf(fid, '  root_init_step   = %.12g\n', optsRun.step_opts.root_init_step);
    fprintf(fid, '  lm_use_lsqnonlin = %d\n', optsRun.step_opts.lm_use_lsqnonlin);
    fprintf(fid, '  lm_tol           = %.12g\n', optsRun.step_opts.lm_tol);
    fprintf(fid, '  lm_maxit         = %d\n', optsRun.step_opts.lm_maxit);
    fprintf(fid, '\n');

    fprintf(fid, 'Target counts after bounds filtering\n');
    fprintf(fid, '  target source = sparse OTM option targets aligned with Guyon finite constraints\n');
    fprintf(fid, '  SPX strike step = %.12g\n', getfield_with_default(targets, 'spx_strike_step', NaN));
    fprintf(fid, '  SPX max targets = %.12g\n', getfield_with_default(targets, 'max_spx_targets', NaN));
    fprintf(fid, '  VIX strike step = %.12g\n', getfield_with_default(targets, 'vix_strike_step', NaN));
    fprintf(fid, '  VIX max strike  = %.12g\n', getfield_with_default(targets, 'vix_max_strike', NaN));
    fprintf(fid, '  VIX max targets = %.12g\n', getfield_with_default(targets, 'max_vix_targets', NaN));
    fprintf(fid, '  VIX includes lowest available strike above future = %d\n', ...
        getfield_with_default(targets, 'vix_include_lowest_above_future', false));
    fprintf(fid, '  nK1 = %d\n', numel(targets.K1));
    fprintf(fid, '  nK1 puts/calls = %d/%d\n', sum(strcmpi(targets.Type1, 'p')), sum(strcmpi(targets.Type1, 'c')));
    fprintf(fid, '  nKV = %d\n', numel(targets.KV));
    fprintf(fid, '  nK2 = %d\n', numel(targets.K2));
    fprintf(fid, '  nK2 puts/calls = %d/%d\n', sum(strcmpi(targets.Type2, 'p')), sum(strcmpi(targets.Type2, 'c')));
    fprintf(fid, '  K1  = %s\n', mat2str(targets.K1(:)', 8));
    fprintf(fid, '  KV  = %s\n', mat2str(targets.KV(:)' * 100, 8));
    fprintf(fid, '  K2  = %s\n', mat2str(targets.K2(:)', 8));
    fprintf(fid, '\n');

    fprintf(fid, 'Initial discrete-prior target audit\n');
    fprintf(fid, '  normalized mass residual = %.6e\n', initial_audit.mass_residual);
    fprintf(fid, '  |F1 residual|            = %.6e\n', initial_audit.abs_F1);
    fprintf(fid, '  |FV residual|            = %.6e\n', initial_audit.abs_FV);
    fprintf(fid, '  max |C1 residual|        = %.6e\n', initial_audit.max_abs_C1);
    fprintf(fid, '  max |CV residual|        = %.6e\n', initial_audit.max_abs_CV);
    fprintf(fid, '  max |C2 residual|        = %.6e\n', initial_audit.max_abs_C2);
    fprintf(fid, '  max |PhiDeltaS|          = %.6e\n', initial_audit.max_abs_DS);
    fprintf(fid, '  max |PhiDeltaL|          = %.6e\n', initial_audit.max_abs_DL);
    fprintf(fid, '\n');

    fprintf(fid, 'Run status\n');
    fprintf(fid, '  converged   = %d\n', run_info.converged);
    fprintf(fid, '  stop_reason = %s\n', run_info.stop_reason);
    fprintf(fid, '  n_iter      = %d\n', run_info.n_iter);
    fprintf(fid, '\n');

    fprintf(fid, 'Diagnostics summary\n');
    fprintf(fid, '  residuals below are against actual Sinkhorn targets\n');
    fprintf(fid, '  mass residual              = %.6e\n', diag.mass_residual);
    fprintf(fid, '  max |S1 target option error| = %.6e\n', diag.max_abs_C1_joint);
    fprintf(fid, '  max |VIX target call error| = %.6e\n', diag.max_abs_CV_joint);
    fprintf(fid, '  max |S2 target option error| = %.6e\n', diag.max_abs_C2_joint);
    fprintf(fid, '  max |S1 raw-market error|  = %.6e\n', diag.max_abs_C1_market);
    fprintf(fid, '  max |VIX raw-market error| = %.6e\n', diag.max_abs_CV_market);
    fprintf(fid, '  max |S2 raw-market error|  = %.6e\n', diag.max_abs_C2_market);
    fprintf(fid, '  active max |martingale residual| = %.6e\n', diag.max_abs_martingale);
    fprintf(fid, '  active max |consistency residual| = %.6e\n', diag.max_abs_consistency);
    fprintf(fid, '  raw max |martingale residual| = %.6e\n', diag.max_abs_martingale_raw);
    fprintf(fid, '  raw max |consistency residual| = %.6e\n', diag.max_abs_consistency_raw);
    fprintf(fid, '\n');

    if isfield(diag, 'residual_alignment') && ~isempty(fieldnames(diag.residual_alignment))
        fprintf(fid, 'Residual alignment check (diagnostic target metrics vs algorithm)\n');
        labels = {'mass', 'C1', 'CV', 'C2'};
        for ii = 1:numel(labels)
            label = labels{ii};
            f_diag = [label, '_diag'];
            f_alg = [label, '_algorithm'];
            f_diff = [label, '_abs_diff'];
            if isfield(diag.residual_alignment, f_diag)
                fprintf(fid, '  %s: diagnostic=%.6e algorithm=%.6e abs_diff=%.6e\n', ...
                    label, diag.residual_alignment.(f_diag), ...
                    diag.residual_alignment.(f_alg), diag.residual_alignment.(f_diff));
            end
        end
        fprintf(fid, '\n');
    end

    write_iteration_snapshot(fid, run_info, 1);
    write_iteration_snapshot(fid, run_info, 100);
    write_iteration_snapshot(fid, run_info, run_info.n_iter);
end

function write_iteration_snapshot(fid, run_info, iter_idx)
    history = run_info.history;
    if isempty(history) || iter_idx < 1 || iter_idx > numel(history.iter) || isnan(history.iter(iter_idx))
        fprintf(fid, '[Outer iter %d]\n', iter_idx);
        fprintf(fid, '  not reached in this run\n\n');
        return;
    end

    fprintf(fid, '[Outer iter %d]\n', iter_idx);
    if isfield(history, 'abs_mass')
        fprintf(fid, '  |mass residual|    = %.3e\n', history.abs_mass(iter_idx));
    end
    fprintf(fid, '  |F1 residual|      = %.3e\n', history.abs_F1(iter_idx));
    fprintf(fid, '  |FV residual|      = %.3e\n', history.abs_FV(iter_idx));
    fprintf(fid, '  max |C1 residual|  = %.3e\n', history.max_abs_C1(iter_idx));
    fprintf(fid, '  max |CV residual|  = %.3e\n', history.max_abs_CV(iter_idx));
    fprintf(fid, '  max |C2 residual|  = %.3e\n', history.max_abs_C2(iter_idx));
    fprintf(fid, '  max |PhiDeltaS|    = %.3e\n', history.max_abs_DS(iter_idx));
    fprintf(fid, '  max |PhiDeltaL|    = %.3e\n', history.max_abs_DL(iter_idx));
    fprintf(fid, '  theta step inf-norm= %.3e\n', history.theta_step_inf(iter_idx));
    if isfield(history, 'step_a1')
        fprintf(fid, '  theta step blocks  = c %.2e | dS0 %.2e | dV0 %.2e | a1 %.2e | aV %.2e | a2 %.2e | DS %.2e | DL %.2e\n', ...
            history.step_c(iter_idx), history.step_dS0(iter_idx), history.step_dV0(iter_idx), ...
            history.step_a1(iter_idx), history.step_aV(iter_idx), history.step_a2(iter_idx), ...
            history.step_DeltaS(iter_idx), history.step_DeltaL(iter_idx));
    end
    fprintf(fid, '\n');
end

function write_experiment_summary(summary_path, exp_root, exp_name, t_snap, tau_T_vix, tau_T_spx, tau_T2, ...
    optsPrior, optsRun, run_info, prior, targets, diag)

    fid = fopen(summary_path, 'w');
    if fid == -1
        error('Could not open summary file for writing: %s', summary_path);
    end
    cleaner = onCleanup(@() fclose(fid));

    [prev_name, prev_log_path] = find_previous_experiment_log(exp_root, exp_name);
    entries = current_summary_entries(exp_name, t_snap, tau_T_vix, tau_T_spx, tau_T2, ...
        optsPrior, optsRun, run_info, prior, targets, diag);

    fprintf(fid, 'Experiment summary\n');
    fprintf(fid, '  experiment = %s\n', exp_name);
    fprintf(fid, '  snapshot_datetime = %s\n', char(t_snap));
    fprintf(fid, '  generated_at = %s\n', char(datetime('now')));
    if strlength(prev_name) > 0
        fprintf(fid, '  previous_experiment = %s\n', char(prev_name));
    else
        fprintf(fid, '  previous_experiment = none found\n');
    end
    fprintf(fid, '\n');

    fprintf(fid, 'What changed from previous experiment\n');
    if strlength(prev_log_path) == 0
        fprintf(fid, '  No previous logs.txt found under %s.\n', exp_root);
    else
        prev_map = parse_log_key_values(prev_log_path);
        n_changes = 0;
        for i = 1:size(entries, 1)
            key = entries{i, 1};
            val = entries{i, 2};
            if isKey(prev_map, key)
                old_val = prev_map(key);
                if ~strcmp(old_val, val)
                    fprintf(fid, '  %s: %s -> %s\n', key, old_val, val);
                    n_changes = n_changes + 1;
                end
            else
                fprintf(fid, '  %s: <not present> -> %s\n', key, val);
                n_changes = n_changes + 1;
            end
        end
        if n_changes == 0
            fprintf(fid, '  No tracked parameter changes detected.\n');
        end
    end
    fprintf(fid, '\n');

    fprintf(fid, 'Current run parameters and status\n');
    for i = 1:size(entries, 1)
        fprintf(fid, '  %s = %s\n', entries{i, 1}, entries{i, 2});
    end
end

function entries = current_summary_entries(exp_name, t_snap, tau_T_vix, tau_T_spx, tau_T2, ...
    optsPrior, optsRun, run_info, prior, targets, diag)

    fc = getfield_with_default(targets, 'finite_consistency_final', struct());
    eq39_lhs = getfield_with_default(fc, 'EL_gap_spx', NaN);
    eq39_rhs = getfield_with_default(fc, 'EV2_vix', NaN);
    eq39_res = getfield_with_default(fc, 'gap_vix_minus_spx', NaN);

    entries = {
        'Experiment', exp_name
        'Snapshot datetime', char(t_snap)
        'tau_T_spx', sprintf('%d', tau_T_spx)
        'tau_T_vix', sprintf('%d', tau_T_vix)
        'tau_T2', sprintf('%d', tau_T2)
        'alpha', sprintf('%.12g', optsPrior.alpha)
        'nS1', sprintf('%d', optsPrior.nS1)
        'nV', sprintf('%d', optsPrior.nV)
        'nZ', sprintf('%d', optsPrior.nZ)
        'delta', sprintf('%.12g', prior.delta)
        'F12', sprintf('%.12g', prior.F12)
        's1_hi', sprintf('%.12g', prior.meta.s1_hi)
        'v_hi', sprintf('%.12g', prior.meta.v_hi)
        'max_iter', sprintf('%d', optsRun.max_iter)
        'tol_mass', sprintf('%.12g', optsRun.tol_mass)
        'tol_F1', sprintf('%.12g', optsRun.tol_F1)
        'tol_FV', sprintf('%.12g', optsRun.tol_FV)
        'tol_C1', sprintf('%.12g', optsRun.tol_C1)
        'tol_CV', sprintf('%.12g', optsRun.tol_CV)
        'tol_C2', sprintf('%.12g', optsRun.tol_C2)
        'tol_DS', sprintf('%.12g', optsRun.tol_DS)
        'tol_DL', sprintf('%.12g', optsRun.tol_DL)
        'delta_damping', sprintf('%.12g', optsRun.step_opts.delta_damping)
        'delta_backtrack_max', sprintf('%d', optsRun.step_opts.delta_backtrack_max)
        'delta_step_cap', sprintf('%.12g', optsRun.step_opts.delta_step_cap)
        'scalar_damping', sprintf('%.12g', optsRun.step_opts.scalar_damping)
        'dS0_damping', sprintf('%.12g', optsRun.step_opts.dS0_damping)
        'dV0_damping', sprintf('%.12g', optsRun.step_opts.dV0_damping)
        'a1_damping', sprintf('%.12g', optsRun.step_opts.a1_damping)
        'aV_damping', sprintf('%.12g', optsRun.step_opts.aV_damping)
        'a2_damping', sprintf('%.12g', optsRun.step_opts.a2_damping)
        'final_marginal_sweeps', sprintf('%d', optsRun.step_opts.final_marginal_sweeps)
        'final_c_normalization', sprintf('%d', optsRun.step_opts.final_c_normalization)
        'fzero_tol', sprintf('%.12g', optsRun.step_opts.fzero_tol)
        'root_max_expand', sprintf('%d', optsRun.step_opts.root_max_expand)
        'root_init_step', sprintf('%.12g', optsRun.step_opts.root_init_step)
        'lm_use_lsqnonlin', sprintf('%d', optsRun.step_opts.lm_use_lsqnonlin)
        'lm_tol', sprintf('%.12g', optsRun.step_opts.lm_tol)
        'lm_maxit', sprintf('%d', optsRun.step_opts.lm_maxit)
        'spx_strike_step', sprintf('%.12g', getfield_with_default(targets, 'spx_strike_step', NaN))
        'max_spx_targets', sprintf('%.12g', getfield_with_default(targets, 'max_spx_targets', NaN))
        'vix_strike_step', sprintf('%.12g', getfield_with_default(targets, 'vix_strike_step', NaN))
        'vix_max_strike', sprintf('%.12g', getfield_with_default(targets, 'vix_max_strike', NaN))
        'max_vix_targets', sprintf('%.12g', getfield_with_default(targets, 'max_vix_targets', NaN))
        'vix_include_lowest_above_future', sprintf('%d', getfield_with_default(targets, 'vix_include_lowest_above_future', false))
        'nK1', sprintf('%d', numel(targets.K1))
        'nK1 puts/calls', sprintf('%d/%d', sum(strcmpi(targets.Type1, 'p')), sum(strcmpi(targets.Type1, 'c')))
        'nKV', sprintf('%d', numel(targets.KV))
        'nK2', sprintf('%d', numel(targets.K2))
        'nK2 puts/calls', sprintf('%d/%d', sum(strcmpi(targets.Type2, 'p')), sum(strcmpi(targets.Type2, 'c')))
        'Eq39 LHS E2[L(S2)]-E1[L(F12 S1)]', sprintf('%.8f', eq39_lhs)
        'Eq39 RHS E^V[V^2]', sprintf('%.8f', eq39_rhs)
        'Eq39 residual (RHS-LHS)', sprintf('%.8e', eq39_res)
        'converged', sprintf('%d', run_info.converged)
        'stop_reason', run_info.stop_reason
        'n_iter', sprintf('%d', run_info.n_iter)
        'mass residual', sprintf('%.6e', diag.mass_residual)
        'max |S1 target option error|', sprintf('%.6e', diag.max_abs_C1_joint)
        'max |VIX target call error|', sprintf('%.6e', diag.max_abs_CV_joint)
        'max |S2 target option error|', sprintf('%.6e', diag.max_abs_C2_joint)
        'active max |martingale residual|', sprintf('%.6e', diag.max_abs_martingale)
        'active max |consistency residual|', sprintf('%.6e', diag.max_abs_consistency)
        'raw max |martingale residual|', sprintf('%.6e', diag.max_abs_martingale_raw)
        'raw max |consistency residual|', sprintf('%.6e', diag.max_abs_consistency_raw)
    };
end

function [prev_name, prev_log_path] = find_previous_experiment_log(exp_root, exp_name)
    prev_name = "";
    prev_log_path = "";

    if ~exist(exp_root, 'dir')
        return;
    end

    D = dir(exp_root);
    D = D([D.isdir]);
    names = string({D.name});
    keep = names ~= "." & names ~= ".." & names ~= string(exp_name);
    D = D(keep);
    if isempty(D)
        return;
    end

    [~, ord] = sort([D.datenum], 'descend');
    D = D(ord);
    for i = 1:numel(D)
        candidate = fullfile(exp_root, D(i).name, 'logs.txt');
        if exist(candidate, 'file')
            prev_name = string(D(i).name);
            prev_log_path = string(candidate);
            return;
        end
    end
end

function kv = parse_log_key_values(log_path)
    txt = fileread(char(log_path));
    lines = regexp(txt, '\r\n|\n|\r', 'split');
    kv = containers.Map('KeyType', 'char', 'ValueType', 'char');

    for i = 1:numel(lines)
        line = strtrim(lines{i});
        if startsWith(line, 'Experiment:')
            kv('Experiment') = strtrim(regexprep(line, '^Experiment:\s*', ''));
        elseif startsWith(line, 'Snapshot datetime:')
            kv('Snapshot datetime') = strtrim(regexprep(line, '^Snapshot datetime:\s*', ''));
        elseif startsWith(line, 'SPX/VIX maturity setup:')
            parse_maturity_setup_line(kv, line);
        elseif contains(line, '=')
            parts = regexp(line, '^\s*([^=]+?)\s*=\s*(.*?)\s*$', 'tokens', 'once');
            if ~isempty(parts)
                kv(strtrim(parts{1})) = strtrim(parts{2});
            end
        end
    end
end

function parse_maturity_setup_line(kv, line)
    tokens = regexp(line, '(tau_T_spx|tau_T_vix|tau_T2)=([0-9]+)', 'tokens');
    for i = 1:numel(tokens)
        kv(tokens{i}{1}) = tokens{i}{2};
    end
end

function write_consistency_check(check_path, exp_name, t_snap, tau_T_vix, tau_T_spx, tau_T2, targets)

    fid = fopen(check_path, 'w');
    if fid == -1
        error('Could not open consistency check file for writing: %s', check_path);
    end
    cleaner = onCleanup(@() fclose(fid));

    fprintf(fid, 'Experiment: %s\n', exp_name);
    fprintf(fid, 'Snapshot datetime: %s\n', char(t_snap));
    fprintf(fid, 'SPX/VIX maturity setup: tau_T_spx=%d, tau_T_vix=%d, tau_T2=%d\n', ...
        tau_T_spx, tau_T_vix, tau_T2);
    fprintf(fid, '\n');

    fprintf(fid, 'Eq (39) finite consistency check: E2[L(S2)] - E1[L(F12*S1)] = E^V[V^2]\n');
    fprintf(fid, '\n');

    if isfield(targets, 'finite_consistency_raw')
        fprintf(fid, 'Finite consistency: raw selected targets\n');
        write_finite_consistency(fid, targets.finite_consistency_raw);
        fprintf(fid, '\n');
    end
    if isfield(targets, 'finite_consistency_adjusted')
        fprintf(fid, 'Finite consistency: VIX-adjusted selected targets\n');
        write_finite_consistency(fid, targets.finite_consistency_adjusted);
        fprintf(fid, '\n');
    end
    if isfield(targets, 'finite_consistency_final')
        fprintf(fid, 'Finite consistency: final bounded targets\n');
        write_finite_consistency(fid, targets.finite_consistency_final);
        fprintf(fid, '\n');
    end
end

function write_finite_consistency(fid, cons)
    fprintf(fid, '  E[V^2] from selected VIX targets      = %.8f\n', cons.EV2_vix);
    fprintf(fid, '  E[L(S2)] from selected SPX T2 targets = %.8f\n', cons.EL_S2);
    fprintf(fid, '  E[L(F12*S1)] from selected SPX T1     = %.8f\n', cons.EL_F12S1);
    fprintf(fid, '  Eq (39) LHS  E2[L(S2)] - E1[L(F12*S1)] = %.8f\n', cons.EL_gap_spx);
    fprintf(fid, '  Eq (39) RHS  E^V[V^2]                   = %.8f\n', cons.EV2_vix);
    fprintf(fid, '  Eq (39) residual (RHS - LHS)            = %.8e\n', cons.gap_vix_minus_spx);
    fprintf(fid, '  Eq (39) relative error (LHS-RHS)/RHS    = %.6f%%\n', cons.rel_error * 100);
end
