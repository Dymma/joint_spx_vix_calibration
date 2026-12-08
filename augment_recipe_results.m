% AUGMENT_RECIPE_RESULTS  Add calibration-free market metrics to the batch CSV.
%
% Joins, by date, the per-date recipe rows (exps/batch_recipe/*/row.csv) with
% quantities computed directly from the raw option chains -- NO recalibration,
% so this can be re-run any time a new metric idea appears, in minutes.
%
% Added columns (per date):
%   skew_T1, skew_T2   market smile steepness: IV(0.90*F) - IV(F), vol points
%   iv_atm_T1, iv_atm_T2  at-the-forward market implied vol (vol points)
%   n_quotes_T1, n_quotes_T2, n_quotes_VIX   raw quoted OTM strikes per leg
%   S0                 SPX spot at the snapshot
%
% Output: exps/batch_recipe/all_dates_augmented.csv
% Run AFTER (or during) the batch; dates without a row.csv are skipped.
clear; clc; restoredefaultpath; addpath(genpath('src'));

out_root = fullfile('exps', 'batch_recipe');
files = dir(fullfile(out_root, '*', 'row.csv'));
if isempty(files), error('No row.csv under %s.', out_root); end

load('data/AllData.mat', 'MarketData');
E = MarketData.EligibleSnapshots;

rows = cell(numel(files), 1);
for i = 1:numel(files)
    Ti = readtable(fullfile(files(i).folder, files(i).name), 'TextType', 'string');
    [~, d] = fileparts(files(i).folder);   % folder name is the yyyy-mm-dd date
    d = string(d);
    er = E(string(datestr(E.t, 'yyyy-mm-dd')) == d & E.is_eligible, :);
    A = struct('skew_T1',NaN,'skew_T2',NaN,'iv_atm_T1',NaN,'iv_atm_T2',NaN, ...
        'n_quotes_T1',NaN,'n_quotes_T2',NaN,'n_quotes_VIX',NaN,'S0',NaN);
    try
        t_snap = er.t(1);
        spx_day = MarketData.SPX_Opt(MarketData.SPX_Opt.t == t_snap, :);
        [S1s, ~] = build_spx_target_slice(spx_day, double(er.tau_T_spx(1)), 10);
        [S2s, ~] = build_spx_target_slice(spx_day, double(er.tau_T2(1)), 10);
        VIXs = MarketData.VIX_Opt(MarketData.VIX_Opt.t == t_snap & ...
            MarketData.VIX_Opt.tau_d == double(er.tau_T_vix(1)), :);
        [A.skew_T1, A.iv_atm_T1] = smile_slope(S1s);
        [A.skew_T2, A.iv_atm_T2] = smile_slope(S2s);
        A.n_quotes_T1 = height(S1s); A.n_quotes_T2 = height(S2s);
        A.n_quotes_VIX = height(VIXs);
        A.S0 = S1s.S(1);
    catch
        % leave NaNs; the join still succeeds
    end
    rows{i} = [Ti, struct2table(A)];
end

% union-of-columns vertical merge (schema tolerant)
allv = {};
for i = 1:numel(rows), allv = union(allv, rows{i}.Properties.VariableNames, 'stable'); end
T = table();
for i = 1:numel(rows)
    Ti = rows{i};
    missing = setdiff(allv, Ti.Properties.VariableNames);
    for k = 1:numel(missing), Ti.(missing{k}) = NaN; end
    Ti = Ti(:, allv);
    if isempty(T), T = Ti; else, T = [T; Ti]; end %#ok<AGROW>
end
T = sortrows(T, 'snapshot');
writetable(T, fullfile(out_root, 'all_dates_augmented.csv'));
fprintf('Wrote %d augmented rows -> %s\n', height(T), fullfile(out_root, 'all_dates_augmented.csv'));

function [slope, atm] = smile_slope(slice)
% Market smile steepness from the raw OTM chain: IV(0.90*F) - IV(F), vol pts.
    F = slice.F(1);
    K = slice.K(:); iv = slice.IV(:);
    good = isfinite(K) & isfinite(iv) & iv > 0;
    K = K(good); iv = iv(good);
    [K, o] = sort(K); iv = iv(o);
    [K, iu] = unique(K); iv = iv(iu);
    if numel(K) < 4 || min(K) > 0.92*F || max(K) < F
        slope = NaN; atm = NaN; return;
    end
    atm  = 100 * interp1(K, iv, F, 'linear');
    lowk = 100 * interp1(K, iv, 0.90*F, 'linear', NaN);
    slope = lowk - atm;
end
