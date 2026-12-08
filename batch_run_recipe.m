% BATCH_RUN_RECIPE  Run the final method (consistency-enforced, liquid-band
% recipe) on every eligible snapshot and write one wide row.csv per date.
%
% Per date: (1) marginal fits + floored prior, mirroring pipeline_guyon.m
% exactly (VIX calls-only chain, Nx=200, SVI->BL->fmincon, tail-aware prior
% with v_lo floor); (2) consistency tilt of the S2 density; (3) liquid-band
% targets (SPX |K/F-1|<=10% thinned to 13/14, VIX <=2.5x future, 13) with the
% C2 consistency price increment; (4) canonical Sinkhorn solve; (5) metrics row.
%
% Resumable: dates with row.csv or error.txt are skipped. Safe to run several
% shards concurrently:  SHARD=1/4 .. SHARD=4/4  (each takes every 4th date).
%
% Env: SHARD (default 1/1), MAX_ITER (default 180), BAND (default 0.10),
%      OUT (default batch_recipe).
% Merge afterwards with collect_recipe_results.m.
clear; clc; restoredefaultpath; addpath(genpath('src'));

shard_str = getenv('SHARD'); if isempty(shard_str), shard_str = '1/1'; end
tok = sscanf(shard_str, '%d/%d'); shard_k = tok(1); shard_n = tok(2);
max_iter = str2double(getenv('MAX_ITER')); if ~isfinite(max_iter), max_iter = 180; end
band = str2double(getenv('BAND')); if ~isfinite(band), band = 0.10; end
damp = str2double(getenv('DAMP')); if ~isfinite(damp), damp = 0; end  % 1 = damped fallback
out_tag = getenv('OUT'); if isempty(out_tag), out_tag = 'batch_recipe'; end

out_root = fullfile('exps', out_tag);
if ~exist(out_root, 'dir'), mkdir(out_root); end

load('data/AllData.mat', 'MarketData');
E = MarketData.EligibleSnapshots;
rows = sortrows(E(E.is_eligible, :), 't');
n = height(rows);
fprintf('Recipe batch: %d eligible snapshots, shard %d/%d, max_iter=%d -> %s\n', ...
    n, shard_k, shard_n, max_iter, out_root);

for i = shard_k:shard_n:n
    t_snap   = rows.t(i);
    date_str = datestr(t_snap, 'yyyy-mm-dd');
    exp_dir  = fullfile(out_root, date_str);
    row_csv  = fullfile(exp_dir, 'row.csv');
    err_txt  = fullfile(exp_dir, 'error.txt');
    if exist(row_csv, 'file') || exist(err_txt, 'file')
        fprintf('[%3d/%3d] %s skip\n', i, n, date_str); continue;
    end
    if ~exist(exp_dir, 'dir'), mkdir(exp_dir); end

    t_one = tic;
    try
        row = run_one_recipe_date(MarketData, rows(i,:), band, max_iter, exp_dir, damp);
        row.runtime_sec = toc(t_one);
        writetable(struct2table(row), row_csv);
        fprintf('[%3d/%3d] %s ok  C2=%.3f putrel=%+.1f%%  (%.0fs)\n', ...
            i, n, date_str, row.max_abs_C2, 100*row.t2_put_rel_mean, row.runtime_sec);
    catch ME
        fid = fopen(err_txt, 'w');
        if fid ~= -1
            fprintf(fid, 'snapshot: %s\nerror: %s\nidentifier: %s\n', date_str, ME.message, ME.identifier);
            for k = 1:numel(ME.stack), fprintf(fid, '  at %s (line %d)\n', ME.stack(k).name, ME.stack(k).line); end
            fclose(fid);
        end
        fprintf('[%3d/%3d] %s ERROR: %s\n', i, n, date_str, ME.message);
    end
end
fprintf('Shard %d/%d finished.\n', shard_k, shard_n);

%% ===================== per-date pipeline =====================
function row = run_one_recipe_date(MarketData, erow, band, max_iter, exp_dir, damp)
    if nargin < 6, damp = 0; end
    t_snap = erow.t(1);
    tau_v = double(erow.tau_T_vix(1)); tau_s = double(erow.tau_T_spx(1)); tau_2 = double(erow.tau_T2(1));

    SPX_Opt = MarketData.SPX_Opt; VIX_Opt = MarketData.VIX_Opt; VIX_Fut = MarketData.VIX_Fut;
    spx_day = SPX_Opt(SPX_Opt.t == t_snap, :);
    [S1s, ~] = build_spx_target_slice(spx_day, tau_s, 10);
    [S2s, ~] = build_spx_target_slice(spx_day, tau_2, 10);
    VIXs = VIX_Opt(VIX_Opt.t == t_snap & VIX_Opt.tau_d == tau_v, :);
    Vfut = VIX_Fut(VIX_Fut.t == t_snap & VIX_Fut.tau_d == tau_v, :);
    if isempty(S1s) || isempty(S2s) || isempty(VIXs) || isempty(Vfut)
        error('missing slice data');
    end

    K1m = S1s.K; V1m = S1s.O; T1t = cellstr(string(S1s.opt_type));
    F1 = S1s.F(1); DF1 = S1s.P(1); T1 = S1s.tau(1); S01 = S1s.S(1); q1 = S1s.q(1);
    K2m = S2s.K; V2m = S2s.O; T2t = cellstr(string(S2s.opt_type));
    F2 = S2s.F(1); DF2 = S2s.P(1); T2 = S2s.tau(1); S02 = S2s.S(1); q2 = S2s.q(1);

    % Full traded OTM chain (puts below the future, calls above), NOT calls
    % only: calls-only omits the traded low-strike VIX puts, the only market
    % information on the low-VIX tail, and fabricates that tail instead
    % (src/calibration/run_guyon_pipeline_for_snapshot.m documents the
    % consequence: near-zero VIX states with a singular local (DeltaS,DeltaL)
    % solve).
    Fv = Vfut.mid(1);
    VC = VIXs(isfinite(VIXs.mid) & VIXs.mid > 0, :);
    is_otm_vix = (strcmpi(string(VC.opt_type), 'p') & VC.K <= Fv) | ...
                 (strcmpi(string(VC.opt_type), 'c') & VC.K >= Fv);
    VC = sortrows(VC(is_otm_vix, :), 'K');
    KVm = VC.K; Vmix = VC.mid; TVt = cellstr(string(VC.opt_type));
    Tvix = VC.tau(1); DFv = VC.P(1);
    % Calibration targets need call prices (constraint prices calls): convert
    % the OTM puts via parity C = P + DF*(F - K); the density fit below uses
    % the untouched mixed put/call mids.
    CVm = Vmix; isPv = strcmpi(TVt, 'p');
    CVm(isPv) = Vmix(isPv) + DFv * (Fv - KVm(isPv));
    delta = T2 - T1;

    % ---- marginal fits (pipeline_guyon.m settings, no plots, quiet fmincon) --
    fq = optimoptions('fmincon','Algorithm','interior-point','Display','off', ...
        'MaxFunctionEvaluations',1e7,'MaxIterations',12000,'TolFun',1e-12,'TolX',1e-12);
    oS = struct('Nx',200,'x_pad',3,'spline_smooth',5e-4,'eps_floor',1e-14, ...
        'weight_type','abs','plotFigure',false,'verbose',false,'fmincon_opts',fq);
    [xg1, ~, qo1] = plot_spx_smile_fmincon_density(K1m, V1m, T1t, F1, DF1, T1, S01, q1, oS);
    [xg2, ~, qo2] = plot_spx_smile_fmincon_density(K2m, V2m, T2t, F2, DF2, T2, S02, q2, oS);
    oV = struct('Nx',200,'x_pad',3,'xmax_cap',200,'spline_smooth',5e-4,'eps_floor',1e-14, ...
        'fit_to_market',true, ...   % fit the density to the TRADED OTM put/call prices
        'weight_type','rel','plotFigure',false,'verbose',false,'fmincon_opts',fq);
    [xgv, ~, qov] = plot_vix_smile_fmincon_density(KVm, Vmix, TVt, Fv, DFv, Tvix, oV);

    % ---- floored prior (pipeline_guyon.m floor branch) ----------------------
    oP = struct('alpha',1e-3,'nS1',45,'nV',45,'nZ',25,'verbose',false);
    oP.alpha_s1 = oP.alpha; oP.alpha_v = oP.alpha;
    oP.v_hi_cap = 1.5; oP.v_lo_floor = 0.50 * min(KVm) / 100;
    prior = build_guyon_prior_tailaware(xg1, qo1, xgv/100, qov*100, F1, F2, T1, T2, oP);

    % ---- consistency tilt ----------------------------------------------------
    [q2c, cs2] = build_consistent_s2_varswap(xg2, qo2, xg1, qo1, xgv/100, qov*100, ...
        F1, F2, delta, struct('verbose', false));

    % ---- liquid-band targets -------------------------------------------------
    % Strikes outside the truncated prior support are unpriceable (model price
    % identically 0/intrinsic for any dual), so the a1/a2 root solves have no
    % root and the sweep collapses to NaN. Clip to the grid support with the
    % same 1% margin the VIX leg already uses (KVd < v_hi*0.99). On short-T1
    % low-vol dates the q=1e-3 quantile truncation reaches only ~+8%, less
    % than the +10% band, so the clip binds there.
    C1call = mixed_to_undisc_calls(K1m, V1m, T1t, F1, DF1);
    C2call = mixed_to_undisc_calls(K2m, V2m, T2t, F2, DF2);
    in1 = K1m >= 1.01*min(prior.s1_grid) & K1m <= 0.99*max(prior.s1_grid);
    in2 = K2m >= 1.01*min(prior.s2_grid(:)) & K2m <= 0.99*max(prior.s2_grid(:));
    [tK1, tC1, tTy1] = band_targets(K1m(in1), C1call(in1), F1, band, 13);
    [tK2, tC2m, tTy2] = band_targets(K2m(in2), C2call(in2), F2, band, 14);

    x2 = xg2(:); q2raw = qo2(:) / trapz(xg2, qo2);
    c2_delta = zeros(numel(tK2), 1);
    for j = 1:numel(tK2)
        if strcmpi(tTy2{j}, 'p'), pay = max(tK2(j) - x2, 0); else, pay = max(x2 - tK2(j), 0); end
        c2_delta(j) = trapz(x2, pay .* q2c(:)) - trapz(x2, pay .* q2raw);
    end

    FVdec = Fv / 100;
    KVd = KVm(:) / 100; CVu = CVm(:) / DFv / 100;
    keep = isfinite(CVu) & CVu > 0 & KVd <= 2.5*FVdec & KVd < prior.meta.v_hi * 0.99;
    Ks = KVd(keep); Cs = CVu(keep);
    idx = unique(round(linspace(1, numel(Ks), min(13, numel(Ks)))));
    tKV = Ks(idx); tCV = Cs(idx);

    tg = struct('F1',F1,'FV',FVdec,'K1',tK1,'C1',tC1,'Type1',{tTy1}, ...
        'KV',tKV,'CV',tCV,'K2',tK2,'C2',tC2m + c2_delta,'Type2',{tTy2});

    % ---- consistency metrics (model-free, on the raw chains) ----------------
    mf1 = struct('K',K1m(:),'o',V1m(:),'type',{T1t(:)},'F',F1,'DF',DF1);
    mf2 = struct('K',K2m(:),'o',V2m(:),'type',{T2t(:)},'F',F2,'DF',DF2);
    mfv = struct('K',VIXs.K(:)/100,'o',VIXs.mid(:)/100, ...
        'type',{cellstr(string(VIXs.opt_type(:)))},'F',FVdec,'DF',DFv);
    mf = modelfree_consistency_check(mf1, mf2, mfv, T1, T2);
    fc = finite_consistency_from_targets(tg, F1, F2, FVdec, delta);

    % ---- volatility-regime statistics ---------------------------------------
    cdfv = cumtrapz(xgv, qov); cdfv = cdfv / cdfv(end);
    PV30 = 1 - interp1(xgv, cdfv, 30, 'linear', 1);
    PV40 = 1 - interp1(xgv, cdfv, 40, 'linear', 1);
    reach = FVdec * sqrt(delta);

    % ---- calibrate -----------------------------------------------------------
    theta0 = struct('c',0,'dS0',0,'dV0',0, ...
        'K1',tg.K1,'Type1',{tg.Type1},'a1',zeros(size(tg.K1)), ...
        'KV',tg.KV,'aV',zeros(size(tg.KV)), ...
        'K2',tg.K2,'Type2',{tg.Type2},'a2',zeros(size(tg.K2)), ...
        'DeltaS',zeros(numel(prior.s1_grid),numel(prior.v_grid)), ...
        'DeltaL',zeros(numel(prior.s1_grid),numel(prior.v_grid)));
    oR = struct('max_iter',max_iter,'verbose',false,'store_history',false, ...
        'tol_mass',1e-6,'tol_F1',1e-6,'tol_FV',1e-6,'tol_C1',1e-6,'tol_CV',1e-6, ...
        'tol_C2',1e-6,'tol_DS',1e-6,'tol_DL',1e-6, ...
        'use_practical_convergence',true,'tol_arb',1e-4,'halfspread_spx',0.25,'halfspread_vix',0.05);
    oR.step_opts = struct('verbose',false,'delta_damping',1,'delta_backtrack_max',12, ...
        'delta_step_cap',Inf,'final_c_normalization',true,'scalar_damping',1, ...
        'dS0_damping',1,'dV0_damping',1,'a1_damping',1,'aV_damping',1,'a2_damping',1, ...
        'final_marginal_sweeps',5,'fzero_tol',1e-12,'root_max_expand',40,'root_init_step',1, ...
        'lm_use_lsqnonlin',true,'lm_tol',1e-12,'lm_maxit',250);
    if damp   % opt-in damped fallback (DAMP=1) for dates where the pure solve diverges
        oR.step_opts.scalar_damping = 0.7;
        oR.step_opts.a1_damping = 0.5; oR.step_opts.aV_damping = 0.5; oR.step_opts.a2_damping = 0.5;
        oR.step_opts.delta_damping = 0.5;
    end
    [theta_star, run_info] = run_guyon_joint_calibration(prior, theta0, tg, oR);

    r = run_info.last_step_info.residuals;
    isP = strcmpi(tTy2, 'p');
    put_rel = r.C2(isP) ./ max(abs(tg.C2(isP)), 1e-9);
    call_rel = r.C2(~isP) ./ max(abs(tg.C2(~isP)), 1e-9);

    % Per-leg accuracy: price-relative MAPE and implied-volatility MAPE
    % (mean over the leg's strikes), for the cross-date accuracy table.
    mape_C1 = mean(abs(r.C1) ./ max(abs(tg.C1), 1e-9));
    mape_CV = mean(abs(r.CV) ./ max(abs(tg.CV), 1e-9));
    mape_C2 = mean(abs(r.C2) ./ max(abs(tg.C2), 1e-9));
    ivmape_C1 = leg_iv_mape(tg.K1, tg.C1, r.C1, tg.Type1, F1, T1);
    ivmape_CV = leg_iv_mape(tg.KV, tg.CV, r.CV, repmat({'c'},numel(tg.KV),1), FVdec, Tvix);
    ivmape_C2 = leg_iv_mape(tg.K2, tg.C2, r.C2, tg.Type2, F2, T2);

    % ---- row ------------------------------------------------------------------
    row = struct();
    row.snapshot = string(datestr(t_snap, 'yyyy-mm-dd'));
    row.tau_T_vix = tau_v; row.tau_T_spx = tau_s; row.tau_T2 = tau_2; row.delta = delta;
    row.Fvix = Fv; row.F1 = F1; row.F2 = F2;
    row.mf_lhs = mf.spx_fwd_var; row.mf_rhs = mf.EV2; row.mf_rel = mf.rel_error;
    row.finite_rel_band = fc.rel_error;
    row.fitted_rel_before = cs2.rel_before; row.fitted_rel_after = cs2.rel_after;
    row.tilt_a = cs2.a; row.tilt_b = cs2.b; row.tilt_body_dev = cs2.body_deviation;
    row.c2_shift_max = max(abs(c2_delta)); row.c2_shift_mean = mean(abs(c2_delta));
    row.bridge_reach = reach; row.band_edge_sigmas = band / reach;
    row.PV30 = PV30; row.PV40 = PV40;
    row.v_lo = prior.meta.v_lo; row.v_hi = prior.meta.v_hi;
    row.nK1 = numel(tg.K1); row.nKV = numel(tg.KV); row.nK2 = numel(tg.K2);
    row.K2_min = min(tg.K2); row.K2_max = max(tg.K2);
    row.max_iter = max_iter;
    row.converged = double(run_info.converged);
    row.n_iter = run_info.n_iter;
    row.abs_F1 = abs(r.F1); row.abs_FV = abs(r.FV);
    row.relF1 = abs(r.F1) / F1; row.relFV = abs(r.FV) / FVdec;
    row.max_abs_C1 = max(abs(r.C1)); row.max_abs_CV = max(abs(r.CV)); row.max_abs_C2 = max(abs(r.C2));
    row.mape_C1 = mape_C1; row.mape_CV = mape_CV; row.mape_C2 = mape_C2;
    row.ivmape_C1 = ivmape_C1; row.ivmape_CV = ivmape_CV; row.ivmape_C2 = ivmape_C2;
    row.max_mart = max(abs(r.DS(:))); row.max_cons = max(abs(r.DL(:)));
    row.t2_put_rel_mean = mean(put_rel); row.t2_put_rel_max = max(abs(put_rel));
    row.t2_call_rel_max = max(abs(call_rel));

    save(fullfile(exp_dir, 'run_summary.mat'), 'tg', 'theta_star', 'cs2', 'c2_delta', 'row', '-v7');
end

function m = leg_iv_mape(K, Ctgt, resid, Ty, F, T)
% Mean absolute relative implied-volatility error over a leg's strikes:
% invert target price and model price (target + residual) to Black-76 IVs.
    K = K(:); Ctgt = Ctgt(:); resid = resid(:);
    n = numel(K); e = nan(n,1);
    for i = 1:n
        cp = 'c'; if strcmpi(Ty{i}, 'p'), cp = 'p'; end
        st = b76_iv(F, K(i), T, Ctgt(i), cp);
        sm = b76_iv(F, K(i), T, Ctgt(i) + resid(i), cp);
        if isfinite(st) && isfinite(sm) && st > 1e-8
            e(i) = abs(sm - st) / st;
        end
    end
    m = mean(e, 'omitnan');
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

function [K, C, Ty] = band_targets(Kall, Ccall, F, band, nmax)
    K = Kall(:); Ccall = Ccall(:);
    keep = isfinite(K) & isfinite(Ccall) & abs(K./F - 1) <= band;
    K = K(keep); Ccall = Ccall(keep);
    [K, o] = sort(K); Ccall = Ccall(o);
    [K, iu] = unique(K); Ccall = Ccall(iu);
    if numel(K) < 6, error('too few strikes in the liquid band'); end
    idx = unique(round(linspace(1, numel(K), min(nmax, numel(K)))));
    K = K(idx); Ccall = Ccall(idx);
    Ty = repmat({'c'}, numel(K), 1);
    C = Ccall;
    isP = K < F;
    Ty(isP) = {'p'};
    C(isP) = Ccall(isP) - (F - K(isP));
    if any(C < -1e-8), error('negative OTM price after parity'); end
    C = max(C, 0);
end
