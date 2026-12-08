% COLLECT_RECIPE_RESULTS  Merge per-date rows into all_dates.csv and build the
% three thesis tables:
%   tableI_accuracy.csv     legs/constraints x {Mean,Median,Stdev,Min,P75,P95,P99,Max}
%                           (implied-volatility MAPE per leg; the analogue of
%                           Table 1 in Nunes-Ruas-Dias)
%   tableII_consistency.csv consistency estimators x same statistics
%   tableIII_regime.csv     VIX buckets x regime/law metrics
clear; clc; restoredefaultpath; addpath(genpath('src'));

out_root = fullfile('exps', 'batch_recipe');
files = dir(fullfile(out_root, '*', 'row.csv'));
if isempty(files), error('No row.csv under %s. Run batch_run_recipe first.', out_root); end

% Union-of-columns merge: tolerant to schema additions across batch versions
% (missing fields are filled with NaN), so old rows never block a merge.
rowsC = cell(numel(files), 1);
allv = {};
for i = 1:numel(files)
    rowsC{i} = readtable(fullfile(files(i).folder, files(i).name), 'TextType', 'string');
    allv = union(allv, rowsC{i}.Properties.VariableNames, 'stable');
end
T = table();
for i = 1:numel(files)
    Ti = rowsC{i};
    missing = setdiff(allv, Ti.Properties.VariableNames);
    for k = 1:numel(missing)
        Ti.(missing{k}) = NaN;
    end
    Ti = Ti(:, allv);
    if isempty(T), T = Ti; else, T = [T; Ti]; end %#ok<AGROW>
end
T = sortrows(T, 'snapshot');
writetable(T, fullfile(out_root, 'all_dates.csv'));
errs = dir(fullfile(out_root, '*', 'error.txt'));
fprintf('Merged %d rows -> all_dates.csv   (%d error dates)\n', height(T), numel(errs));

statnames = {'Mean','Median','Stdev','Min','P75','P95','P99','Max'};
stats = @(x) [mean(x), median(x), std(x), min(x), prctile(x,75), prctile(x,95), prctile(x,99), max(x)];

% ---- Table I: calibration accuracy (IV MAPE per leg; conditionals absolute) --
rowsI = { ...
    'VIX futures (rel. err.)',        T.relFV; ...
    'VIX options (IV MAPE)',          T.ivmape_CV; ...
    'SPX T1 forward (rel. err.)',     T.relF1; ...
    'SPX T1 options (IV MAPE)',       T.ivmape_C1; ...
    'SPX T2 options (IV MAPE)',       T.ivmape_C2; ...
    'Martingale (max abs.)',          T.max_mart; ...
    'Consistency (max abs.)',         T.max_cons};
TI = array2table(cell2mat(cellfun(@(x) stats(x), rowsI(:,2), 'uni', 0)), 'VariableNames', statnames);
TI = addvars(TI, string(rowsI(:,1)), 'Before', 1, 'NewVariableNames', 'Quantity');
writetable(TI, fullfile(out_root, 'tableI_accuracy.csv'));

% ---- Table II: consistency estimators ----------------------------------------
rowsII = { ...
    'Model-free eq-(4.2) rel. error',      T.mf_rel; ...
    'Finite (band) eq-(4.2) rel. error',   T.finite_rel_band; ...
    'Fitted-marginal rel. error (pre-tilt)', T.fitted_rel_before; ...
    'Tilt: max C2 target shift (pts)',     T.c2_shift_max; ...
    'Tilt: body deviation',                T.tilt_body_dev};
TII = array2table(cell2mat(cellfun(@(x) stats(x), rowsII(:,2), 'uni', 0)), 'VariableNames', statnames);
TII = addvars(TII, string(rowsII(:,1)), 'Before', 1, 'NewVariableNames', 'Quantity');
writetable(TII, fullfile(out_root, 'tableII_consistency.csv'));

% ---- Table III: the regime law ------------------------------------------------
edges = [0 15 20 30 inf];
lbl = {'VIX <= 15','15 < VIX <= 20','20 < VIX <= 30','VIX > 30'};
TIII = table();
for b = 1:4
    m = T.Fvix > edges(b) & T.Fvix <= edges(b+1);
    if ~any(m), continue; end
    TIII = [TIII; table(string(lbl{b}), sum(m), mean(T.Fvix(m)), ...
        mean(T.bridge_reach(m)), mean(T.PV30(m)), ...
        mean(T.t2_put_rel_mean(m)), median(T.t2_put_rel_mean(m)), ...
        mean(T.ivmape_C2(m)), mean(T.max_abs_C2(m)), ...
        'VariableNames', {'Bucket','N','MeanVIX','MeanReach','MeanPV30', ...
        'PutRelMean','PutRelMedian','IVMAPE_C2','MaxAbsC2'})]; %#ok<AGROW>
end
writetable(TIII, fullfile(out_root, 'tableIII_regime.csv'));

% ---- console summary -----------------------------------------------------------
fprintf('\n=== Table I: calibration accuracy (across %d dates) ===\n', height(T)); disp(TI);
fprintf('=== Table II: consistency estimators ===\n'); disp(TII);
fprintf('=== Table III: regime law ===\n'); disp(TIII);
fprintf('corr(put-wing resid, bridge reach) = %+.3f\n', corr(T.t2_put_rel_mean, T.bridge_reach));
fprintf('corr(put-wing resid, |mf eq-4.2|)  = %+.3f\n', corr(T.t2_put_rel_mean, abs(T.mf_rel)));
fprintf('VIX leg within 0.05: %d/%d | conditionals <= 1e-4: %d/%d\n', ...
    sum(T.max_abs_CV <= 0.05), height(T), sum(T.max_mart <= 1e-4 & T.max_cons <= 1e-4), height(T));
