% Batch consistency diagnostics for the Guyon pipeline
%
% This script scans all eligible timestamps in the data provided and checks
% the necessary condition:
%
%   E_V[V^2] = E_2[L(S2)] - E_1[L(F12 S1)]
%

clear; clc; close all;

restoredefaultpath;
addpath(genpath('src'));

%% Experiment output
exp_name = 'consistency_diagnostics_all_dates';
exp_root = 'exps';
exp_dir = fullfile(exp_root, exp_name);
if ~exist(exp_root, 'dir')
    mkdir(exp_root);
end
if ~exist(exp_dir, 'dir')
    mkdir(exp_dir);
end

%% Configuration
consistency_tol_rel = 1e-2;  % relative tolerance |LHS-RHS|/RHS for "consistency met"
min_quotes_per_slice = 10;
min_vix_tau_days = 14;
max_dates_to_run = -1; % -1 = run all eligible dates, otherwise run the first N dates
run_legacy_interpolation_check = false;

%% Load imported market data
load('data/AllData.mat', 'MarketData');

SPX_Opt = MarketData.SPX_Opt;
VIX_Opt = MarketData.VIX_Opt;
VIX_Fut = MarketData.VIX_Fut;
Eligibility = MarketData.EligibleSnapshots;


rows = Eligibility(Eligibility.is_eligible, :);

rows = sortrows(rows, 't');
if max_dates_to_run ~= -1
    if ~(isscalar(max_dates_to_run) && isnumeric(max_dates_to_run) && max_dates_to_run >= 1)
        error('max_dates_to_run must be -1 or a positive integer.');
    end
    rows = rows(1:min(height(rows), floor(max_dates_to_run)), :);
end

%% Run batch diagnostics
results = repmat(empty_result_row(), height(rows), 1);
n_results = 0;

fprintf('Running Guyon consistency diagnostics over %d eligible timestamps.\n', height(rows));

for i = 1:height(rows)
    t_snap = rows.t(i);
    tau_T_vix = rows.tau_T_vix(i);
    tau_T_spx = rows.tau_T_spx(i);
    tau_T2 = rows.tau_T2(i);

    try
        [res, status_msg] = evaluate_date_consistency( ...
            SPX_Opt, VIX_Opt, VIX_Fut, ...
            t_snap, tau_T_vix, tau_T_spx, tau_T2, ...
            min_quotes_per_slice, min_vix_tau_days, consistency_tol_rel);

        n_results = n_results + 1;
        results(n_results) = res;

        if mod(i, 25) == 0 || i == height(rows)
            fprintf('  %d/%d dates processed\n', i, height(rows));
        end
    catch ME
        n_results = n_results + 1;
        failed = empty_result_row();
        failed.t = t_snap;
        failed.tau_T_vix = tau_T_vix;
        failed.tau_T_spx = tau_T_spx;
        failed.tau_T2 = tau_T2;
        failed.status = "error";
        failed.message = string(ME.message);
        results(n_results) = failed;

        status_msg = string(ME.message);
        fprintf('  [%s] failed: %s\n', datestr(t_snap, 'yyyy-mm-dd'), status_msg);
    end
end

results = results(1:n_results);
Results = struct2table(results);
Results = sortrows(Results, 't');

%% Save report and plots
writetable(Results, fullfile(exp_dir, 'consistency_results.csv'));
write_text_report(fullfile(exp_dir, 'consistency_report.txt'), Results, consistency_tol_rel);
make_gap_timeseries_plot(Results, consistency_tol_rel, fullfile(exp_dir, 'consistency_gap_timeseries.png'));
make_scatter_plot(Results, fullfile(exp_dir, 'consistency_scatter.png'));

fprintf('\nSaved diagnostics to:\n');
fprintf('  %s\n', exp_dir);

function res = empty_result_row()
    res = struct( ...
        't', NaT, ...
        'tau_T_vix', NaN, ...
        'tau_T_spx', NaN, ...
        'tau_T2', NaN, ...
        'delta', NaN, ...
        'nK1', NaN, ...
        'nKV', NaN, ...
        'nK2', NaN, ...
        'S1_source', "", ...
        'S2_source', "", ...
        'EV2_vix', NaN, ...
        'EL_S2', NaN, ...
        'EL_F12S1', NaN, ...
        'EL_gap_spx', NaN, ...
        'gap_vix_minus_spx', NaN, ...
        'abs_gap', NaN, ...
        'rel_error', NaN, ...
        'abs_rel_error', NaN, ...
        'is_met', false, ...
        'status', "", ...
        'message', "");
end

function [res, status_msg] = evaluate_date_consistency( ...
    SPX_Opt, VIX_Opt, VIX_Fut, ...
    t_snap, tau_T_vix, tau_T_spx, tau_T2, ...
    min_quotes_per_slice, min_vix_tau_days, consistency_tol_rel)

    res = empty_result_row();
    res.t = t_snap;
    res.tau_T_vix = tau_T_vix;
    res.tau_T_spx = tau_T_spx;
    res.tau_T2 = tau_T2;
    res.delta = (tau_T2 - tau_T_spx) / 365;

    if tau_T_vix < min_vix_tau_days
        res.status = "skipped";
        res.message = sprintf('VIX maturity %d is below the minimum threshold.', tau_T_vix);
        status_msg = "skipped";
        return;
    end

    spx_day = SPX_Opt(SPX_Opt.t == t_snap, :);
    vix_day = VIX_Opt(VIX_Opt.t == t_snap, :);
    fut_day = VIX_Fut(VIX_Fut.t == t_snap, :);

    vix_slice = sortrows(vix_day(vix_day.tau_d == tau_T_vix, :), 'K');
    fut_row = fut_day(fut_day.tau_d == tau_T_vix, :);

    vix_calls = vix_slice(strcmpi(string(vix_slice.opt_type), 'c'), :);
    vix_calls = vix_calls(isfinite(vix_calls.mid) & vix_calls.mid > 0, :);

    S1_slice = build_spx_target_slice(spx_day, tau_T_spx, min_quotes_per_slice);
    S2_slice = build_spx_target_slice(spx_day, tau_T2, min_quotes_per_slice);

    Fvix = fut_row.mid(1);
    V_slice_cons = build_vix_consistency_slice(vix_calls, Fvix);
    S1_slice_cons = build_spx_consistency_slice(S1_slice);
    S2_slice_cons = build_spx_consistency_slice(S2_slice);

    EV2_vix = compute_vix_second_moment(V_slice_cons, Fvix);

    F2 = S2_slice.F(1);
    EL_S2 = compute_log_contract_moment(S2_slice_cons, F2, res.delta);
    % Methodology equation (49): E_1[L(F12*S1)] expands around F(t,T)
    % but the constant term is L(F12*F(t,T)) = L(F(t,T+delta)).
    % Therefore the log anchor here is F2, while the OTM split still comes
    % from the S1 slice forward.
    EL_F12S1 = compute_log_contract_moment(S1_slice_cons, F2, res.delta);
    EL_gap_spx = EL_S2 - EL_F12S1;

    gap = EV2_vix - EL_gap_spx;
    % Relative error of the necessary condition, (LHS - RHS) / RHS, with
    % RHS = E_V[V^2]. Signed: positive means the SPX log-contract gap
    % overstates variance relative to the VIX second moment.
    rel_error = (EL_gap_spx - EV2_vix) / EV2_vix;

    res.nK1 = numel(unique(S1_slice.K));
    res.nKV = numel(unique(vix_calls.K));
    res.nK2 = numel(unique(S2_slice.K));
    res.S1_source = string(S1_slice.source(1));
    res.S2_source = string(S2_slice.source(1));
    res.EV2_vix = EV2_vix;
    res.EL_S2 = EL_S2;
    res.EL_F12S1 = EL_F12S1;
    res.EL_gap_spx = EL_gap_spx;
    res.gap_vix_minus_spx = gap;
    res.abs_gap = abs(gap);
    res.rel_error = rel_error;
    res.abs_rel_error = abs(rel_error);
    res.is_met = abs(rel_error) <= consistency_tol_rel;
    res.status = "ok";
    res.message = "";

    if res.is_met
        status_msg = "met";
    else
        status_msg = "not met";
    end
end

function val = compute_vix_second_moment(vix_slice, Fvix)
    tbl = canonicalize_otm_slice(vix_slice);
    deltaK = strike_increments(tbl.K);
    % Market quotes are in VIX index points. The Guyon calibration state
    % uses decimal VIX, so the second moment must be converted by 100^2.
    val_points = Fvix^2 + 2 * sum(deltaK .* tbl.undisc_price, 'omitnan');
    val = val_points / 100^2;
end

function val = compute_log_contract_moment(spx_slice, F_anchor, delta)
    tbl = canonicalize_otm_slice(spx_slice);
    deltaK = strike_increments(tbl.K);
    kernel = deltaK ./ max(tbl.K.^2, eps);
    val = (-2 / delta) * log(max(F_anchor, eps)) ...
        + (2 / delta) * sum(kernel .* tbl.undisc_price, 'omitnan');
end

function tbl = canonicalize_otm_slice(tbl_in)
    tbl = tbl_in;

    if ~ismember('price', tbl.Properties.VariableNames)
        if ismember('mid', tbl.Properties.VariableNames)
            tbl.price = tbl.mid;
        elseif ismember('O', tbl.Properties.VariableNames)
            tbl.price = tbl.O;
        else
            error('Slice is missing a price-like column (expected price, mid, or O).');
        end
    end

    if ~ismember('undisc_price', tbl.Properties.VariableNames)
        if ismember('P', tbl.Properties.VariableNames)
            tbl.undisc_price = tbl.price ./ tbl.P;
        else
            error('Slice is missing discount factor P needed to undiscount prices.');
        end
    end

    tbl = sortrows(tbl, 'K');
    [K_unique, ia] = unique(tbl.K, 'stable');
    tbl = tbl(ia, :);
    tbl.K = K_unique;
end

function tbl = build_vix_consistency_slice(vix_calls, Fvix)
    K = unique(vix_calls.K);
    n = numel(K);

    tbl = table();
    tbl.K = K(:);
    tbl.P = zeros(n, 1);
    tbl.price = zeros(n, 1);
    tbl.undisc_price = zeros(n, 1);

    for i = 1:n
        rows = vix_calls(vix_calls.K == K(i), :);
        if isempty(rows)
            continue;
        end

        P_i = rows.P(1);
        c_undisc = rows.mid(1) / P_i;
        if K(i) < Fvix
            undisc_i = max(c_undisc - Fvix + K(i), 0);
        else
            undisc_i = c_undisc;
        end

        tbl.P(i) = P_i;
        tbl.undisc_price(i) = undisc_i;
        tbl.price(i) = undisc_i * P_i;
    end
end

function tbl = build_spx_consistency_slice(spx_slice)
    K = unique(spx_slice.K);
    F0 = spx_slice.F(1);
    n = numel(K);

    tbl = table();
    tbl.K = K(:);
    tbl.P = zeros(n, 1);
    tbl.price = zeros(n, 1);
    tbl.undisc_price = zeros(n, 1);

    for i = 1:n
        rows = spx_slice(spx_slice.K == K(i), :);
        P_i = rows.P(1);

        put_rows = rows(strcmpi(string(rows.opt_type), 'p'), :);
        call_rows = rows(strcmpi(string(rows.opt_type), 'c'), :);

        if K(i) < F0
            if ~isempty(put_rows)
                undisc_i = put_rows.price(1) / put_rows.P(1);
            elseif ~isempty(call_rows)
                undisc_i = max(call_rows.price(1) / call_rows.P(1) - F0 + K(i), 0);
            else
                error('No usable SPX quote found at strike %.4f.', K(i));
            end
        elseif K(i) > F0
            if ~isempty(call_rows)
                undisc_i = call_rows.price(1) / call_rows.P(1);
            elseif ~isempty(put_rows)
                undisc_i = max(put_rows.price(1) / put_rows.P(1) + F0 - K(i), 0);
            else
                error('No usable SPX quote found at strike %.4f.', K(i));
            end
        else
            vals = [];
            if ~isempty(put_rows)
                vals(end+1) = put_rows.price(1) / put_rows.P(1); %#ok<AGROW>
            end
            if ~isempty(call_rows)
                vals(end+1) = call_rows.price(1) / call_rows.P(1); %#ok<AGROW>
            end
            if isempty(vals)
                error('No usable ATM SPX quote found at strike %.4f.', K(i));
            end
            undisc_i = mean(vals);
        end

        tbl.P(i) = P_i;
        tbl.undisc_price(i) = undisc_i;
        tbl.price(i) = undisc_i * P_i;
    end
end

function dK = strike_increments(K)
    K = K(:);
    n = numel(K);
    dK = zeros(n, 1);
    if n == 0
        return;
    elseif n == 1
        dK(1) = 0;
        return;
    end

    dK(1) = K(2) - K(1);
    dK(end) = K(end) - K(end-1);
    if n > 2
        dK(2:end-1) = 0.5 * (K(3:end) - K(1:end-2));
    end
end

function write_text_report(fname, Results, consistency_tol_rel)
    fid = fopen(fname, 'w');
    if fid == -1
        error('Could not open %s for writing.', fname);
    end
    cleaner = onCleanup(@() fclose(fid));

    ok_rows = Results(strcmp(Results.status, "ok"), :);
    skip_rows = Results(strcmp(Results.status, "skipped"), :);
    met_rows = ok_rows(ok_rows.is_met, :);
    fail_rows = ok_rows(~ok_rows.is_met, :);
    err_rows = Results(~strcmp(Results.status, "ok") & ~strcmp(Results.status, "skipped"), :);
    fprintf(fid, 'Relative tolerance for "met": %.4g%% of E_V[V^2]  (|LHS-RHS|/RHS)\n\n', consistency_tol_rel * 100);

    fprintf(fid, '  total timestamps scanned  = %d\n', height(Results));
    fprintf(fid, '  successful evaluations    = %d\n', height(ok_rows));
    fprintf(fid, '  consistency met          = %d\n', height(met_rows));
    fprintf(fid, '  consistency not met      = %d\n', height(fail_rows));
    fprintf(fid, '  skipped evaluations     = %d\n', height(skip_rows));
    fprintf(fid, '  failed evaluations       = %d\n\n', height(err_rows));

    fprintf(fid, 'Dates where consistency was met\n');
    if isempty(met_rows)
        fprintf(fid, '  none\n');
    else
        for i = 1:height(met_rows)
            fprintf(fid, '  %s | rel = %+.4g%% | gap = %.6e | nK1=%d nKV=%d nK2=%d | S1=%s S2=%s\n', ...
                datestr(met_rows.t(i), 'yyyy-mm-dd HH:MM:SS'), ...
                met_rows.rel_error(i) * 100, ...
                met_rows.gap_vix_minus_spx(i), ...
                met_rows.nK1(i), met_rows.nKV(i), met_rows.nK2(i), ...
                char(met_rows.S1_source(i)), char(met_rows.S2_source(i)));
        end
    end

    fprintf(fid, '\nDates where consistency was not met\n');
    if isempty(fail_rows)
        fprintf(fid, '  none\n');
    else
        for i = 1:height(fail_rows)
            fprintf(fid, '  %s | rel = %+.4g%% | gap = %.6e | EV2=%.6e | SPXgap=%.6e | nK1=%d nKV=%d nK2=%d | S1=%s S2=%s\n', ...
                datestr(fail_rows.t(i), 'yyyy-mm-dd HH:MM:SS'), ...
                fail_rows.rel_error(i) * 100, ...
                fail_rows.gap_vix_minus_spx(i), ...
                fail_rows.EV2_vix(i), ...
                fail_rows.EL_gap_spx(i), ...
                fail_rows.nK1(i), fail_rows.nKV(i), fail_rows.nK2(i), ...
                char(fail_rows.S1_source(i)), char(fail_rows.S2_source(i)));
        end
    end

    if ~isempty(err_rows)
        fprintf(fid, '\nDates with failed evaluation\n');
        for i = 1:height(err_rows)
            fprintf(fid, '  %s | %s\n', ...
                datestr(err_rows.t(i), 'yyyy-mm-dd HH:MM:SS'), ...
                char(err_rows.message(i)));
        end
    end

    if ~isempty(skip_rows)
        fprintf(fid, '\nDates skipped by sample rule\n');
        for i = 1:height(skip_rows)
            fprintf(fid, '  %s | %s\n', ...
                datestr(skip_rows.t(i), 'yyyy-mm-dd HH:MM:SS'), ...
                char(skip_rows.message(i)));
        end
    end
end

function make_gap_timeseries_plot(Results, consistency_tol_rel, fname)
    ok_rows = Results(strcmp(Results.status, "ok"), :);
    if isempty(ok_rows)
        return;
    end

    x = datenum(ok_rows.t);
    rel_pct = ok_rows.rel_error * 100;
    tol_pct = consistency_tol_rel * 100;

    h = figure('Color', 'w', 'Position', [100 100 1300 500], 'Visible', 'off');
    hold on;
    yline(0, 'k-', 'LineWidth', 1);
    yline(tol_pct, '--', 'Color', [0.6 0.6 0.6], 'LineWidth', 1);
    yline(-tol_pct, '--', 'Color', [0.6 0.6 0.6], 'LineWidth', 1);

    met_mask = ok_rows.is_met;
    plot(x, rel_pct, '-', 'Color', [0.70 0.70 0.70], 'LineWidth', 0.75);
    plot(x(met_mask), rel_pct(met_mask), 'o', ...
        'MarkerSize', 4, ...
        'MarkerFaceColor', [0.15 0.55 0.20], ...
        'MarkerEdgeColor', [0.15 0.55 0.20], ...
        'LineStyle', 'none');
    plot(x(~met_mask), rel_pct(~met_mask), 'o', ...
        'MarkerSize', 4, ...
        'MarkerFaceColor', [0.80 0.20 0.20], ...
        'MarkerEdgeColor', [0.80 0.20 0.20], ...
        'LineStyle', 'none');

    datetick('x', 'yyyy-mm-dd', 'keeplimits');
    xtickangle(30);
    title('Guyon Necessary-Condition Relative Error Over Time');
    xlabel('Date');
    ylabel('(E_2[L(S2)] - E_1[L(F12 S1)] - E_V[V^2]) / E_V[V^2]  [%]');
    legend({'Zero error', 'Tolerance', '', 'Relative error', 'Met', 'Not met'}, 'Location', 'best');
    grid on;

    exportgraphics(h, fname, 'Resolution', 300);
    close(h);
end

function make_scatter_plot(Results, fname)
    ok_rows = Results(strcmp(Results.status, "ok"), :);
    if isempty(ok_rows)
        return;
    end

    x = ok_rows.EL_gap_spx;
    y = ok_rows.EV2_vix;
    lo = min([x; y]);
    hi = max([x; y]);

    h = figure('Color', 'w', 'Position', [100 100 700 650], 'Visible', 'off');
    hold on;
    plot([lo hi], [lo hi], 'k--', 'LineWidth', 1);

    met_mask = ok_rows.is_met;
    scatter(x(met_mask), y(met_mask), 28, [0.15 0.55 0.20], 'filled');
    scatter(x(~met_mask), y(~met_mask), 28, [0.80 0.20 0.20], 'filled');

    title('VIX Second Moment vs SPX-Implied Log-Contract Quantity');
    xlabel('E_2[L(S2)] - E_1[L(F12 S1)]');
    ylabel('E_V[V^2]');
    legend({'45-degree line', 'Met', 'Not met'}, 'Location', 'best');
    grid on;
    axis tight;

    exportgraphics(h, fname, 'Resolution', 300);
    close(h);
end
