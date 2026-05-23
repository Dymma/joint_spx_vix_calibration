function [SPX_Opt, VIX_Opt, VIX_Fut] = load_guyon_raw_csv_snapshot(t_snap, data_dir)
%LOAD_GUYON_RAW_CSV_SNAPSHOT Import one raw CSV snapshot for Guyon runs.
%
% This is used by pipeline_guyon_2018.m so that the comparison run depends
% directly on the added 2018 CSV files, not on data/AllData.mat.

    if nargin < 2 || isempty(data_dir)
        data_dir = 'data';
    end

    date_tag = datestr(t_snap, 'yyyy-mm-dd');

    spx_file = fullfile(data_dir, 'SPX_Opt', sprintf('SP_%s.csv', date_tag));
    vix_file = fullfile(data_dir, 'VIX_Opt', sprintf('VX_%s.csv', date_tag));
    fut_file = fullfile(data_dir, 'VIX_Fut', sprintf('VX_%s.csv', date_tag));

    require_file(spx_file);
    require_file(vix_file);
    require_file(fut_file);

    SPX_Opt = normalize_option_snapshot(readtable(spx_file), 'SPX', t_snap);
    VIX_Opt = normalize_option_snapshot(readtable(vix_file), 'VIX', t_snap);
    VIX_Fut = normalize_future_snapshot(readtable(fut_file), t_snap);

    if isempty(SPX_Opt)
        error('Raw SPX snapshot %s has no usable rows after filtering.', spx_file);
    end
    if isempty(VIX_Opt)
        error('Raw VIX option snapshot %s has no usable rows after filtering.', vix_file);
    end
    if isempty(VIX_Fut)
        error('Raw VIX future snapshot %s has no usable rows after filtering.', fut_file);
    end

    fprintf('Loaded raw CSV snapshot:\n');
    fprintf('  SPX options rows = %d\n', height(SPX_Opt));
    fprintf('  VIX options rows = %d\n', height(VIX_Opt));
    fprintf('  VIX futures rows = %d\n', height(VIX_Fut));
end

function require_file(fname)
    if exist(fname, 'file') ~= 2
        error('Required raw data file not found: %s', fname);
    end
end

function tbl = normalize_option_snapshot(tbl, asset_name, t_snap)
    tbl = normalize_datetime_col(tbl, 't');
    tbl = normalize_datetime_col(tbl, 'T');
    tbl = normalize_text_col(tbl, 'opt_type');
    tbl = normalize_text_col(tbl, 'root_cycle');

    needed = {'tau_d', 'tau', 'K', 'bid', 'mid', 'ask', 'under_mid', 'r', 'P', 'F', 'IV'};
    tbl = normalize_numeric_cols(tbl, needed);
    if ~ismember('divyield', tbl.Properties.VariableNames)
        tbl.divyield = zeros(height(tbl), 1);
    else
        tbl = normalize_numeric_cols(tbl, {'divyield'});
    end

    keep = tbl.t == t_snap;
    if strcmpi(asset_name, 'SPX')
        keep = keep & strcmpi(string(tbl.root_cycle), "SPX7");
    elseif strcmpi(asset_name, 'VIX')
        keep = keep & strcmpi(string(tbl.root_cycle), "VX7");
    end

    keep = keep & ismember(lower(string(tbl.opt_type)), ["c", "p"]);
    keep = keep & isfinite(tbl.tau_d) & tbl.tau_d > 0;
    keep = keep & isfinite(tbl.tau) & tbl.tau > 0;
    keep = keep & isfinite(tbl.K) & tbl.K > 0;
    keep = keep & isfinite(tbl.F) & tbl.F > 0;
    keep = keep & isfinite(tbl.P) & tbl.P > 0;
    keep = keep & isfinite(tbl.r);
    keep = keep & isfinite(tbl.IV) & tbl.IV > 0;
    keep = keep & isfinite(tbl.bid) & isfinite(tbl.mid) & isfinite(tbl.ask);
    keep = keep & tbl.bid > 0 & tbl.mid > 0 & tbl.ask > 0;
    keep = keep & tbl.bid <= tbl.mid & tbl.mid <= tbl.ask;
    keep = keep & tbl.ask > tbl.bid;

    tbl = tbl(keep, :);
    tbl.OTM = compute_otm_flag(tbl.opt_type, tbl.K, tbl.F);
    tbl = tbl(tbl.OTM == 1, :);

    key_vars = intersect({'t', 'T', 'tau_d', 'opt_type', 'K', 'root_cycle'}, tbl.Properties.VariableNames, 'stable');
    if ~isempty(key_vars)
        [~, ia] = unique(tbl(:, key_vars), 'rows', 'stable');
        tbl = tbl(ia, :);
    end

    tbl = sortrows(tbl, {'t', 'tau_d', 'opt_type', 'K'});
end

function tbl = normalize_future_snapshot(tbl, t_snap)
    tbl = normalize_datetime_col(tbl, 't');
    tbl = normalize_datetime_col(tbl, 'T');
    if ismember('T_opt', tbl.Properties.VariableNames)
        tbl = normalize_datetime_col(tbl, 'T_opt');
    end

    needed = {'tau_d', 'tau', 'bid', 'mid', 'ask', 'r', 'P'};
    tbl = normalize_numeric_cols(tbl, needed);

    keep = tbl.t == t_snap;
    keep = keep & isfinite(tbl.tau_d) & tbl.tau_d > 0;
    keep = keep & isfinite(tbl.tau) & tbl.tau > 0;
    keep = keep & isfinite(tbl.bid) & isfinite(tbl.mid) & isfinite(tbl.ask);
    keep = keep & tbl.bid > 0 & tbl.mid > 0 & tbl.ask > 0;
    keep = keep & tbl.bid <= tbl.mid & tbl.mid <= tbl.ask;
    keep = keep & isfinite(tbl.P) & tbl.P > 0;

    tbl = tbl(keep, :);
    tbl = sortrows(tbl, {'t', 'tau_d'});
end

function tbl = normalize_datetime_col(tbl, var_name)
    if ~ismember(var_name, tbl.Properties.VariableNames)
        return;
    end
    if isdatetime(tbl.(var_name))
        return;
    end
    tbl.(var_name) = datetime(string(tbl.(var_name)), 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
end

function tbl = normalize_text_col(tbl, var_name)
    if ~ismember(var_name, tbl.Properties.VariableNames)
        tbl.(var_name) = strings(height(tbl), 1);
    else
        tbl.(var_name) = string(tbl.(var_name));
    end
end

function tbl = normalize_numeric_cols(tbl, vars)
    for i = 1:numel(vars)
        var_name = vars{i};
        if ~ismember(var_name, tbl.Properties.VariableNames)
            tbl.(var_name) = nan(height(tbl), 1);
        elseif ~isnumeric(tbl.(var_name))
            tbl.(var_name) = str2double(string(tbl.(var_name)));
        end
    end
end

function otm = compute_otm_flag(opt_type, K, F)
    typ = lower(string(opt_type));
    otm = zeros(size(K));
    otm(typ == "c" & K >= F) = 1;
    otm(typ == "p" & K <= F) = 1;
end
