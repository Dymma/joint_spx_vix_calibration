function [slice, info] = build_spx_target_slice(spx_day, target_tau_d, min_quotes_per_slice)
%BUILD_SPX_TARGET_SLICE Build the SPX slice used by the Guyon pipelines.
%
% The target SPX maturity is aligned to a VIX maturity. If the SPX market
% data already contains that maturity, the function returns the exact OTM
% market slice. Otherwise it interpolates implied total variance between
% the nearest lower and upper SPX maturities, which is the maturity
% alignment required by the Guyon SPX/VIX setting.
%
% Output columns are intentionally compatible with both the calibration
% pipeline and the consistency diagnostics: price and O contain the same
% discounted option value.

    if nargin < 3 || isempty(min_quotes_per_slice)
        min_quotes_per_slice = 10;
    end

    target_tau_d = double(target_tau_d);
    info = empty_info(target_tau_d);

    if isempty(spx_day)
        slice = table();
        return;
    end

    tau_col = tau_days(spx_day);
    exact_match = any(tau_col == target_tau_d);

    if exact_match
        exact_slice = spx_day(tau_col == target_tau_d, :);
        exact_slice = sortrows(exact_slice, {'opt_type', 'K'});
        if height(exact_slice) >= min_quotes_per_slice
            slice = make_slice_table_from_market(exact_slice, "exact", target_tau_d);
            info.source = "exact";
            info.n_rows = height(slice);
            info.n_unique_strikes = numel(unique(slice.K));
            return;
        end
    end

    spx_taus = sort(unique(tau_col));
    lower_taus = spx_taus(spx_taus < target_tau_d);
    upper_taus = spx_taus(spx_taus > target_tau_d);
    if isempty(lower_taus) || isempty(upper_taus)
        slice = table();
        return;
    end

    tau_lo = lower_taus(end);
    tau_hi = upper_taus(1);
    info.tau_lo = tau_lo;
    info.tau_hi = tau_hi;

    data_lo = spx_day(tau_col == tau_lo, :);
    data_hi = spx_day(tau_col == tau_hi, :);

    if height(data_lo) < min_quotes_per_slice || height(data_hi) < min_quotes_per_slice
        slice = table();
        return;
    end

    tau_target = target_tau_d / 365;
    tau_lo_years = data_lo.tau(1);
    tau_hi_years = data_hi.tau(1);
    if ~(tau_lo_years < tau_target && tau_target < tau_hi_years)
        slice = table();
        return;
    end

    w = (tau_target - tau_lo_years) / max(tau_hi_years - tau_lo_years, eps);

    F_i = interp_scalar(data_lo.F(1), data_hi.F(1), w);
    P_i = interp_scalar(data_lo.P(1), data_hi.P(1), w);
    r_i = pick_rate(data_lo, data_hi, P_i, tau_target, w);
    S_i = pick_underlying(data_lo, data_hi, w);
    q_i = pick_dividend(data_lo, data_hi, S_i, F_i, tau_target, w);
    T_i = dateshift(data_lo.t(1), 'start', 'day') + days(target_tau_d) + hours(16);

    day_out = table();

    for opt = ["p", "c"]
        sub_lo = filter_opt_type(data_lo, opt);
        sub_hi = filter_opt_type(data_hi, opt);
        if isempty(sub_lo) || isempty(sub_hi)
            continue;
        end

        K_target = overlapping_strike_grid(sub_lo.K, sub_hi.K);
        if isempty(K_target)
            continue;
        end

        IV_lo = interp_curve(sub_lo.K, sub_lo.IV, K_target);
        IV_hi = interp_curve(sub_hi.K, sub_hi.IV, K_target);

        valid_iv = isfinite(IV_lo) & isfinite(IV_hi) & IV_lo > 0 & IV_hi > 0;
        if ~any(valid_iv)
            continue;
        end

        K_target = K_target(valid_iv);
        IV_lo = IV_lo(valid_iv);
        IV_hi = IV_hi(valid_iv);

        TV_lo = IV_lo.^2 .* tau_lo_years;
        TV_hi = IV_hi.^2 .* tau_hi_years;
        TV_i = TV_lo + w .* (TV_hi - TV_lo);
        valid_tv = isfinite(TV_i) & TV_i > 0;
        if ~any(valid_tv)
            continue;
        end

        K_target = K_target(valid_tv);
        TV_i = TV_i(valid_tv);
        IV_i = sqrt(TV_i ./ tau_target);
        price_i = bsm_price(char(opt), F_i, K_target, tau_target, P_i, IV_i);
        otm_i = compute_otm_flag(char(opt), K_target, F_i);

        keep_otm = (otm_i == 1);
        if ~any(keep_otm)
            continue;
        end

        K_target = K_target(keep_otm);
        IV_i = IV_i(keep_otm);
        price_i = price_i(keep_otm);
        otm_i = otm_i(keep_otm);

        n_out = numel(K_target);
        new_rows = table();
        new_rows.t = repmat(data_lo.t(1), n_out, 1);
        new_rows.T = repmat(T_i, n_out, 1);
        new_rows.tau_d = repmat(target_tau_d, n_out, 1);
        new_rows.taud = repmat(target_tau_d, n_out, 1);
        new_rows.tau = repmat(tau_target, n_out, 1);
        new_rows.opt_type = repmat(cellstr(opt), n_out, 1);
        new_rows.K = K_target(:);
        new_rows.price = price_i(:);
        new_rows.O = price_i(:);
        new_rows.S = repmat(S_i, n_out, 1);
        new_rows.r = repmat(r_i, n_out, 1);
        new_rows.P = repmat(P_i, n_out, 1);
        new_rows.q = repmat(q_i, n_out, 1);
        new_rows.F = repmat(F_i, n_out, 1);
        new_rows.IV = IV_i(:);
        new_rows.OTM = otm_i(:);
        new_rows.source = repmat("interpolated", n_out, 1);

        day_out = [day_out; new_rows];
    end

    if isempty(day_out)
        slice = table();
    else
        slice = sortrows(day_out, {'opt_type', 'K'});
        info.source = "interpolated";
        info.n_rows = height(slice);
        info.n_unique_strikes = numel(unique(slice.K));
    end
end

function info = empty_info(target_tau_d)
    info = struct( ...
        'source', "", ...
        'target_tau_d', target_tau_d, ...
        'tau_lo', NaN, ...
        'tau_hi', NaN, ...
        'n_rows', 0, ...
        'n_unique_strikes', 0);
end

function tau_col = tau_days(tbl)
    if ismember('tau_d', tbl.Properties.VariableNames)
        tau_col = tbl.tau_d;
    elseif ismember('taud', tbl.Properties.VariableNames)
        tau_col = tbl.taud;
    else
        tau_col = round(tbl.tau * 365);
    end
end

function slice = make_slice_table_from_market(tbl, source_label, target_tau_d)
    slice = table();
    slice.t = tbl.t;
    slice.T = tbl.T;
    slice.tau_d = repmat(target_tau_d, height(tbl), 1);
    slice.taud = repmat(target_tau_d, height(tbl), 1);
    slice.tau = tbl.tau;
    slice.opt_type = cellstr(string(tbl.opt_type));
    slice.K = tbl.K;
    slice.price = pick_price_column(tbl);
    slice.O = slice.price;
    slice.S = repmat(pick_under_mid_scalar(tbl), height(tbl), 1);
    slice.r = pick_column_or_default(tbl, 'r', zeros(height(tbl), 1));
    slice.P = tbl.P;
    slice.q = repmat(pick_divyield_scalar(tbl), height(tbl), 1);
    slice.F = tbl.F;
    slice.IV = tbl.IV;
    if ismember('OTM', tbl.Properties.VariableNames)
        slice.OTM = tbl.OTM;
    else
        slice.OTM = compute_otm_flag(string(tbl.opt_type), tbl.K, tbl.F);
    end
    slice.source = repmat(string(source_label), height(tbl), 1);
end

function price = pick_price_column(tbl)
    if ismember('mid', tbl.Properties.VariableNames)
        price = tbl.mid;
    elseif ismember('O', tbl.Properties.VariableNames)
        price = tbl.O;
    elseif ismember('price', tbl.Properties.VariableNames)
        price = tbl.price;
    else
        error('SPX slice is missing a price-like column: expected mid, O, or price.');
    end
end

function vals = pick_column_or_default(tbl, var_name, fallback)
    if ismember(var_name, tbl.Properties.VariableNames)
        vals = tbl.(var_name);
    else
        vals = fallback;
    end
end

function sub = filter_opt_type(tbl, opt)
    sub = tbl(strcmpi(string(tbl.opt_type), string(opt)), :);
end

function K_target = overlapping_strike_grid(K1, K2)
    K1 = unique(K1(:));
    K2 = unique(K2(:));
    lo = max(min(K1), min(K2));
    hi = min(max(K1), max(K2));
    if ~(isfinite(lo) && isfinite(hi) && lo < hi)
        K_target = [];
        return;
    end

    strike_step = 25;
    lo_grid = strike_step * ceil(lo / strike_step);
    hi_grid = strike_step * floor(hi / strike_step);
    if lo_grid > hi_grid
        K_target = [];
        return;
    end
    K_target = (lo_grid:strike_step:hi_grid)';
end

function yq = interp_curve(x, y, xq)
    x = x(:);
    y = y(:);
    valid = isfinite(x) & isfinite(y);
    x = x(valid);
    y = y(valid);
    [x, ia] = unique(x);
    y = y(ia);

    if numel(x) < 2
        yq = nan(size(xq));
        return;
    end

    method = 'linear';
    if numel(x) >= 4
        method = 'pchip';
    end
    yq = interp1(x, y, xq, method, NaN);
end

function otm = compute_otm_flag(opt_type, K, F)
    typ = lower(string(opt_type));
    otm = zeros(size(K));
    otm(typ == "c" & K >= F) = 1;
    otm(typ == "p" & K <= F) = 1;
end

function S = pick_underlying(data_lo, data_hi, w)
    S_lo = pick_under_mid_scalar(data_lo);
    S_hi = pick_under_mid_scalar(data_hi);
    S = interp_scalar(S_lo, S_hi, w);
end

function q = pick_dividend(data_lo, data_hi, S_i, F_i, tau_target, w)
    if ismember('divyield', data_lo.Properties.VariableNames) && ismember('divyield', data_hi.Properties.VariableNames)
        q = interp_scalar(data_lo.divyield(1), data_hi.divyield(1), w);
    elseif ismember('q', data_lo.Properties.VariableNames) && ismember('q', data_hi.Properties.VariableNames)
        q = interp_scalar(data_lo.q(1), data_hi.q(1), w);
    elseif S_i > 0 && F_i > 0 && tau_target > 0
        q = -log(max(F_i / S_i, eps)) / tau_target;
    else
        q = 0;
    end
end

function r = pick_rate(data_lo, data_hi, P_i, tau_target, w)
    if ismember('r', data_lo.Properties.VariableNames) && ismember('r', data_hi.Properties.VariableNames)
        r = interp_scalar(data_lo.r(1), data_hi.r(1), w);
    elseif P_i > 0 && tau_target > 0
        r = -log(P_i) / tau_target;
    else
        r = 0;
    end
end

function val = pick_under_mid_scalar(tbl)
    if ismember('under_mid', tbl.Properties.VariableNames)
        val = tbl.under_mid(1);
    elseif ismember('S', tbl.Properties.VariableNames)
        val = tbl.S(1);
    else
        val = tbl.F(1);
    end
end

function val = pick_divyield_scalar(tbl)
    if ismember('divyield', tbl.Properties.VariableNames)
        val = tbl.divyield(1);
    elseif ismember('q', tbl.Properties.VariableNames)
        val = tbl.q(1);
    else
        val = 0;
    end
end

function v = interp_scalar(v1, v2, w)
    v = v1 + w * (v2 - v1);
end

function price = bsm_price(opt_type, F, K, tau, P, IV)
    if strcmpi(opt_type, 'c')
        phi = 1;
    else
        phi = -1;
    end

    sigma_sqrt_t = max(IV .* sqrt(max(tau, eps)), sqrt(eps));
    d1 = (log(max(F ./ K, eps)) + 0.5 .* IV.^2 .* tau) ./ sigma_sqrt_t;
    d2 = d1 - sigma_sqrt_t;

    price = P .* phi .* (F .* normcdf(phi .* d1) - K .* normcdf(phi .* d2));
    price = max(price, 0);
end
