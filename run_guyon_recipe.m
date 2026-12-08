% RUN_GUYON_RECIPE  Guyon's full recipe as a unit (Puzzle Solved, Sec 4.1 + Sec 7):
%   (1) VIX-anchored consistency: the S2 marginal is reshaped (minimal
%       exponential tilt, build_consistent_s2_varswap) so eq-(4.2) holds with
%       the VIX-implied E[V^2] as the anchor -- S1 and VIX stay market.
%   (2) Liquid strikes only: calibration targets are Guyon's exact Fig-9.1
%       strike set (data/guyon_2018_strikes.csv), not the deep-OTM grid.
%   C2 targets carry the consistency PRICE DELTA on top of the market mids
%   (same-integrator difference, as in the old merged pipeline), so the target
%   smile is the market smile minimally shifted to feasibility.
%
% Reuses the floored prior + fitted marginals from exps/2018_08_01_floor
% (prior depends only on S1+VIX marginals, so the S2 tilt does not affect it).
% Writes to exps/<RECIPE_EXP or guyon_recipe_2018_08_01>/ -- nothing else touched.
clear; clc; restoredefaultpath; addpath(genpath('src'));

exp_name = getenv('RECIPE_EXP');
if isempty(exp_name), exp_name = 'guyon_recipe_2018_08_01'; end
max_iter = str2double(getenv('MAX_ITER'));
if ~isfinite(max_iter) || max_iter < 1, max_iter = 300; end

out_dir = fullfile('exps', exp_name);
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

S = load('exps/2018_08_01_floor/run_state.mat');   % prior + marginals + market meta
prior = S.prior;
legs  = load_guyon_strikes_csv('data/guyon_2018_strikes.csv', '2018-08-01');
delta = S.T_2 - S.T_1;

%% (1) Consistent S2 marginal: VIX-anchored minimal tilt (paper Sec 4.1 direction)
[q2c, cs2] = build_consistent_s2_varswap( ...
    S.xgrid_2, S.q_opt_2, S.xgrid_1, S.q_opt_1, ...
    S.xgrid_vix / 100, S.q_opt_vix * 100, ...
    S.F_1, S.F_2, delta, struct('verbose', true));
fprintf('eq-4.2 rel: %+.3f%% -> %+.3f%% | E[S2c]=%.4f (F2=%.4f) | body move=%.2e\n', ...
    100*cs2.rel_before, 100*cs2.rel_after, cs2.mean_after, S.F_2, cs2.body_deviation);

%% (2) Targets on Guyon's exact liquid strikes
tg = struct();
tg.F1 = S.F_1;
tg.FV = legs.VIX.forward / 100;

[C1, Ty1] = mixed_to_undisc_otm_prices(legs.SPX_T1.K, legs.SPX_T1.mid, legs.SPX_T1.opt_type, S.F_1, S.DF_1);
tg.K1 = legs.SPX_T1.K(:); tg.C1 = C1(:); tg.Type1 = Ty1(:);

% VIX (anchor, untouched): Guyon OTM quotes -> calls by parity, decimal units.
Kv = legs.VIX.K(:); midv = legs.VIX.mid(:); tyv = legs.VIX.opt_type(:); Fvp = legs.VIX.forward;
undisc = midv / S.DF_vix; isP = strcmpi(tyv, 'p');
cal = undisc; cal(isP) = undisc(isP) + (Fvp - Kv(isP));
tg.KV = Kv / 100; tg.CV = cal / 100;
keepV = tg.KV < prior.meta.v_hi * 0.99;
tg.KV = tg.KV(keepV); tg.CV = tg.CV(keepV);

% S2: Guyon market mids + consistency price delta (q2c vs raw, same integrator).
[C2m, Ty2] = mixed_to_undisc_otm_prices(legs.SPX_T2.K, legs.SPX_T2.mid, legs.SPX_T2.opt_type, S.F_2, S.DF_2);
tg.K2 = legs.SPX_T2.K(:); tg.Type2 = Ty2(:);
x2 = S.xgrid_2(:); q2raw = S.q_opt_2(:) / trapz(S.xgrid_2, S.q_opt_2);
c2_delta = zeros(numel(tg.K2), 1);
for j = 1:numel(tg.K2)
    if strcmpi(tg.Type2{j}, 'p'), pay = max(tg.K2(j) - x2, 0); else, pay = max(x2 - tg.K2(j), 0); end
    c2_delta(j) = trapz(x2, pay .* q2c(:)) - trapz(x2, pay .* q2raw);
end
tg.C2 = C2m(:) + c2_delta;
fprintf('C2 consistency delta: max|shift|=%.4f mean|shift|=%.4f over %d strikes\n', ...
    max(abs(c2_delta)), mean(abs(c2_delta)), numel(tg.K2));

[tg.K1, o] = sort(tg.K1); tg.C1 = tg.C1(o); tg.Type1 = tg.Type1(o);
[tg.K2, o] = sort(tg.K2); tg.C2 = tg.C2(o); tg.Type2 = tg.Type2(o); c2_delta = c2_delta(o);
[tg.KV, o] = sort(tg.KV); tg.CV = tg.CV(o);
fprintf('Targets: nK1=%d [%g,%g]  nKV=%d  nK2=%d [%g,%g]\n', ...
    numel(tg.K1), min(tg.K1), max(tg.K1), numel(tg.KV), numel(tg.K2), min(tg.K2), max(tg.K2));

% Finite + model-free style consistency on the final targets, for the record.
fc = finite_consistency_from_targets(tg, S.F_1, S.F_2, S.Fvix/100, delta);
fprintf('finite eq-4.2 on recipe targets: rel=%+.3f%% (band-truncated; continuous is the enforced one)\n', 100*fc.rel_error);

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

%% (4) Report + plots
r = run_info.last_step_info.residuals;
fprintf('\n=== RECIPE RESULT (%s) ===\n', exp_name);
fprintf('converged=%d stop=%s n_iter=%d\n', run_info.converged, run_info.stop_reason, run_info.n_iter);
fprintf('max|C1|=%.4f  max|CV|=%.6f  max|C2|=%.4f  |F1|=%.4f |FV|=%.6f\n', ...
    max(abs(r.C1)), max(abs(r.CV)), max(abs(r.C2)), abs(r.F1), abs(r.FV));
fprintf('mart=%.2e cons=%.2e\n', max(abs(r.DS(:))), max(abs(r.DL(:))));
fprintf('\nper-strike S2 (target = market + consistency delta):\n');
for j = 1:numel(tg.K2)
    fprintf('  K=%4d %s  mkt=%8.4f  delta=%+7.4f  tgt=%8.4f  resid=%+8.4f (%+6.1f%%)\n', ...
        tg.K2(j), tg.Type2{j}, tg.C2(j)-c2_delta(j), c2_delta(j), tg.C2(j), ...
        r.C2(j), 100*r.C2(j)/max(abs(tg.C2(j)),1e-9));
end

plot_recipe_smiles(prior, theta_star, legs, fullfile(out_dir,'recipe_smiles.png'), ...
    struct('date_str','2018-08-01','run_info',run_info,'cs2',cs2));
save(fullfile(out_dir,'run_state.mat'), 'prior','theta_star','run_info','tg','legs','cs2','c2_delta','q2c');
fprintf('Outputs in %s\n', out_dir);
