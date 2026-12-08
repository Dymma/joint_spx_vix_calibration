% RUN_GUYON_RECIPE_DATE  Guyon full recipe (consistent S2 + liquid strikes) for
% ANY date with a completed floored run (reuses its marginals + prior; no refit).
%   Strike rule (paper Fig 9.1 density): SPX legs = quoted strikes with
%   |K/F-1| <= BAND (default 0.10), evenly thinned to ~13 (T1) / 14 (T2);
%   VIX = quoted strikes up to VIXCAP*future (default 2.5x), thinned to ~13.
%   S2 targets = market OTM mids + consistency price delta from the minimal
%   VIX-anchored tilt (build_consistent_s2_varswap), same as run_guyon_recipe.
% Env: STATE_MAT (default exps/2021_11_19_floor/run_state.mat),
%      RECIPE_EXP (default guyon_recipe_2021_11_19), MAX_ITER (default 180),
%      BAND (default 0.10).
clear; clc; restoredefaultpath; addpath(genpath('src'));

state_mat = getenv('STATE_MAT');
if isempty(state_mat), state_mat = 'exps/2021_11_19_floor/run_state.mat'; end
exp_name = getenv('RECIPE_EXP');
if isempty(exp_name), exp_name = 'guyon_recipe_2021_11_19'; end
max_iter = str2double(getenv('MAX_ITER'));
if ~isfinite(max_iter) || max_iter < 1, max_iter = 180; end
band = str2double(getenv('BAND'));
if ~isfinite(band) || band <= 0, band = 0.10; end
n_t1 = 13; n_t2 = 14; n_vix = 13; vix_cap_mult = 2.5;

out_dir = fullfile('exps', exp_name);
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

S = load(state_mat);
prior = S.prior;
delta = S.T_2 - S.T_1;
fprintf('Recipe on %s | F1=%.2f F2=%.2f FV=%.3f band=%.0f%%\n', state_mat, S.F_1, S.F_2, S.Fvix, 100*band);

%% (1) Consistent S2 marginal (VIX-anchored minimal tilt)
[q2c, cs2] = build_consistent_s2_varswap( ...
    S.xgrid_2, S.q_opt_2, S.xgrid_1, S.q_opt_1, ...
    S.xgrid_vix / 100, S.q_opt_vix * 100, ...
    S.F_1, S.F_2, delta, struct('verbose', true));
fprintf('eq-4.2 rel: %+.3f%% -> %+.3f%% | body move=%.2e\n', ...
    100*cs2.rel_before, 100*cs2.rel_after, cs2.body_deviation);

%% (2) Liquid-strike targets from the stored market chains
% SPX legs: undiscounted OTM prices via parity from stored undiscounted calls.
[K1, C1, Ty1, iv1] = spx_band_targets(S.spx1Diag, S.F_1, band, n_t1);
[K2, C2m, Ty2, iv2] = spx_band_targets(S.spx2Diag, S.F_2, band, n_t2);

% S2 consistency delta priced with the same integrator.
x2 = S.xgrid_2(:); q2raw = S.q_opt_2(:) / trapz(S.xgrid_2, S.q_opt_2);
c2_delta = zeros(numel(K2), 1);
for j = 1:numel(K2)
    if strcmpi(Ty2{j}, 'p'), pay = max(K2(j) - x2, 0); else, pay = max(x2 - K2(j), 0); end
    c2_delta(j) = trapz(x2, pay .* q2c(:)) - trapz(x2, pay .* q2raw);
end
fprintf('C2 consistency delta: max|shift|=%.4f over %d strikes\n', max(abs(c2_delta)), numel(K2));

% VIX: stored vixDiag is decimal call mids (discounted).
FVdec = S.Fvix / 100;
KVall = S.vixDiag.Kmkt(:); CVall = S.vixDiag.Vmarket_disc(:) / S.DF_vix;
ivV = S.vixDiag.iv_mkt(:);
keep = isfinite(CVall) & CVall > 0 & KVall <= vix_cap_mult * FVdec & KVall < prior.meta.v_hi * 0.99;
KVs = KVall(keep); CVs = CVall(keep); ivVs = ivV(keep);
idx = unique(round(linspace(1, numel(KVs), min(n_vix, numel(KVs)))));
KV = KVs(idx); CV = CVs(idx); ivVsel = ivVs(idx);

tg = struct('F1', S.F_1, 'FV', FVdec, ...
    'K1', K1, 'C1', C1, 'Type1', {Ty1}, ...
    'KV', KV, 'CV', CV, ...
    'K2', K2, 'C2', C2m + c2_delta, 'Type2', {Ty2});
fprintf('Targets: nK1=%d [%g,%g]  nKV=%d [%.3f,%.3f]  nK2=%d [%g,%g]\n', ...
    numel(K1), min(K1), max(K1), numel(KV), min(KV), max(KV), numel(K2), min(K2), max(K2));

%% (3) Calibrate (canonical solver settings)
theta0 = struct('c',0,'dS0',0,'dV0',0, ...
    'K1',tg.K1,'Type1',{tg.Type1},'a1',zeros(size(tg.K1)), ...
    'KV',tg.KV,'aV',zeros(size(tg.KV)), ...
    'K2',tg.K2,'Type2',{tg.Type2},'a2',zeros(size(tg.K2)), ...
    'DeltaS',zeros(numel(prior.s1_grid),numel(prior.v_grid)), ...
    'DeltaL',zeros(numel(prior.s1_grid),numel(prior.v_grid)));

optsRun = struct('max_iter',max_iter,'verbose',true,'store_history',true, ...
    'tol_mass',1e-6,'tol_F1',1e-6,'tol_FV',1e-6,'tol_C1',1e-6,'tol_CV',1e-6, ...
    'tol_C2',1e-6,'tol_DS',1e-6,'tol_DL',1e-6, ...
    'use_practical_convergence',true,'tol_arb',1e-4,'halfspread_spx',0.25,'halfspread_vix',0.05);
optsRun.step_opts = struct('verbose',true,'delta_damping',1,'delta_backtrack_max',12, ...
    'delta_step_cap',Inf,'final_c_normalization',true,'scalar_damping',1, ...
    'dS0_damping',1,'dV0_damping',1,'a1_damping',1,'aV_damping',1,'a2_damping',1, ...
    'final_marginal_sweeps',5,'fzero_tol',1e-12,'root_max_expand',40,'root_init_step',1, ...
    'lm_use_lsqnonlin',true,'lm_tol',1e-12,'lm_maxit',250);

[theta_star, run_info] = run_guyon_joint_calibration(prior, theta0, tg, optsRun);

%% (4) Report + Fig-9.1-style plot
r = run_info.last_step_info.residuals;
fprintf('\n=== RECIPE RESULT (%s) ===\n', exp_name);
fprintf('converged=%d stop=%s n_iter=%d\n', run_info.converged, run_info.stop_reason, run_info.n_iter);
fprintf('max|C1|=%.4f  max|CV|=%.6f  max|C2|=%.4f  |F1|=%.4f |FV|=%.6f\n', ...
    max(abs(r.C1)), max(abs(r.CV)), max(abs(r.C2)), abs(r.F1), abs(r.FV));
fprintf('mart=%.2e cons=%.2e\n', max(abs(r.DS(:))), max(abs(r.DL(:))));
fprintf('\nper-strike S2:\n');
for j = 1:numel(tg.K2)
    fprintf('  K=%5d %s  mkt=%9.4f  delta=%+7.4f  resid=%+8.4f (%+6.1f%%)\n', ...
        tg.K2(j), tg.Type2{j}, C2m(j), c2_delta(j), r.C2(j), 100*r.C2(j)/max(abs(tg.C2(j)),1e-9));
end

legs = struct();
legs.SPX_T1 = struct('K',K1,'mid',C1,'opt_type',{Ty1},'forward',S.F_1, ...
    'tau_d',round(S.T_1*365),'iv_pct',iv1*100,'guyon_fig_iv_pct',iv1*100);
legs.VIX = struct('K',KV*100,'mid',CV*100,'opt_type',{repmat({'c'},numel(KV),1)}, ...
    'forward',S.Fvix,'tau_d',round(S.T_vix*365),'iv_pct',ivVsel*100,'guyon_fig_iv_pct',ivVsel*100);
legs.SPX_T2 = struct('K',K2,'mid',C2m,'opt_type',{Ty2},'forward',S.F_2, ...
    'tau_d',round(S.T_2*365),'iv_pct',iv2*100,'guyon_fig_iv_pct',iv2*100);
tok = regexp(state_mat, '(\d{4})_(\d{2})_(\d{2})', 'tokens', 'once');
if isempty(tok), date_str = exp_name; else, date_str = strjoin(tok, '-'); end
plot_recipe_smiles(prior, theta_star, legs, fullfile(out_dir,'recipe_smiles.png'), ...
    struct('date_str',date_str,'run_info',run_info,'cs2',cs2));
save(fullfile(out_dir,'run_state.mat'), 'prior','theta_star','run_info','tg','legs','cs2','c2_delta','q2c','state_mat');
fprintf('Outputs in %s\n', out_dir);

%% helpers
function [K, C, Ty, ivm] = spx_band_targets(diagS, F, band, nmax)
    K = diagS.Kmkt(:);
    Ccall = diagS.C_market_undisc(:);       % undiscounted CALLS at all quoted strikes
    ivm_all = diagS.iv_mkt(:);
    keep = isfinite(K) & isfinite(Ccall) & abs(K./F - 1) <= band;
    K = K(keep); Ccall = Ccall(keep); ivm_all = ivm_all(keep);
    [K, o] = sort(K); Ccall = Ccall(o); ivm_all = ivm_all(o);
    [K, iu] = unique(K); Ccall = Ccall(iu); ivm_all = ivm_all(iu);
    idx = unique(round(linspace(1, numel(K), min(nmax, numel(K)))));
    K = K(idx); Ccall = Ccall(idx); ivm = ivm_all(idx);
    Ty = repmat({'c'}, numel(K), 1);
    C = Ccall;
    isP = K < F;                             % OTM convention: puts below forward
    Ty(isP) = {'p'};
    C(isP) = Ccall(isP) - (F - K(isP));      % put = call - (F-K), undiscounted
    if any(C < -1e-8), error('Negative OTM price after parity.'); end
    C = max(C, 0);
end
