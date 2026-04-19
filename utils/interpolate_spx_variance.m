function SPX_interp = interpolate_spx_variance(SPX_data)
% INTERPOLATE_SPX_TO_VIX_EXPIRY
%
% Interpolates SPX option implied volatilities to VIX futures expiration
% dates (3rd Wednesday of each month), using two bracketing monthly SPX
% option expiration dates (3rd Friday of each month).
%
% Interpolation is performed on TOTAL VARIANCE (IV^2 * tau) to prevent
% calendar arbitrage, following Bergomi (2016, Eq. 2.15):
%
%   TotalVar(K, tau_vix) = TotalVar(K, tau1)
%                        + w * [TotalVar(K, tau2) - TotalVar(K, tau1)]
%
%   where w = (tau_vix - tau1) / (tau2 - tau1)
%
%   IV_interp(K) = sqrt( TotalVar(K, tau_vix) / tau_vix )
%
% INPUT:
%   SPX_data  - MATLAB table with columns:
%               t (datetime), T (datetime), tau (double), tau_d (double),
%               root_cycle (string/cell), opt_type (string/cell),
%               K (double), IV (double), r (double), P (double),
%               F (double), divyield (double),
%               under_mid (double), under_bid (double), under_ask (double),
%               bid (double), mid (double), ask (double)
%
% OUTPUT:
%   SPX_interp - table with same schema, IVs interpolated to each
%                applicable 3rd Wednesday, one row per (t, T_vix, type, K)

    %----------------------------------------------------------------------
    % 0. Keep only monthly SPX options (root_cycle == 'SPX7')
    %    These expire on the 3rd Friday and bracket the 3rd Wednesday.
    %----------------------------------------------------------------------
    if iscell(SPX_data.root_cycle)
        monthly_mask = strcmp(SPX_data.root_cycle, 'SPX7');
    else
        monthly_mask = SPX_data.root_cycle == "SPX7";
    end
    SPX_monthly = SPX_data(monthly_mask, :);

    % Unique trading timestamps
    trading_days = unique(SPX_monthly.t);
    n_days        = numel(trading_days);

    % Pre-allocate output as a cell array of tables, then vertcat at end
    out_cells = cell(n_days, 1);

    %----------------------------------------------------------------------
    % 1. Loop over each trading day
    %----------------------------------------------------------------------
    for i = 1:n_days

        t_now    = trading_days(i);
        day_mask = SPX_monthly.t == t_now;
        day_data = SPX_monthly(day_mask, :);

        % Available monthly expiry dates for this trading day
        exp_dates = unique(day_data.T);
        if numel(exp_dates) < 2
            continue                        % need at least two maturities
        end

        % All 3rd Wednesdays that fall strictly between the earliest and
        % latest available SPX expiry (and after t_now)
        vix_expiries = third_wednesdays_in_range(exp_dates(1), exp_dates(end));
        vix_expiries = vix_expiries(vix_expiries > t_now);

        day_out = table();

        %------------------------------------------------------------------
        % 2. For each VIX expiry date, find bracketing SPX maturities
        %------------------------------------------------------------------
        for j = 1:numel(vix_expiries)

            T_vix = vix_expiries(j);

            before = exp_dates(exp_dates < T_vix);
            after  = exp_dates(exp_dates > T_vix);
            if isempty(before) || isempty(after)
                continue
            end

            T1 = before(end);   % closest SPX expiry BEFORE T_vix
            T2 = after(1);      % closest SPX expiry AFTER  T_vix

            data_T1 = day_data(day_data.T == T1, :);
            data_T2 = day_data(day_data.T == T2, :);

            % Time to maturity in years (from the data)
            tau1    = data_T1.tau(1);
            tau2    = data_T2.tau(1);
            tau_vix = days(T_vix - t_now) / 365;

            % Interpolation weight (linear in time / total variance axis)
            if tau2 <= tau1
                continue
            end
            w = (tau_vix - tau1) / (tau2 - tau1);

            % Interpolated scalar market variables (weighted average)
            under_mid_i = interp_scalar(data_T1.under_mid(1), data_T2.under_mid(1), w);
            under_bid_i = interp_scalar(data_T1.under_bid(1), data_T2.under_bid(1), w);
            under_ask_i = interp_scalar(data_T1.under_ask(1), data_T2.under_ask(1), w);
            r_i         = interp_scalar(data_T1.r(1),         data_T2.r(1),         w);
            P_i         = interp_scalar(data_T1.P(1),         data_T2.P(1),         w);
            F_i         = interp_scalar(data_T1.F(1),         data_T2.F(1),         w);
            dy_i        = interp_scalar(data_T1.divyield(1),  data_T2.divyield(1),  w);

            %--------------------------------------------------------------
            % 3. Interpolate IV per option type and strike
            %--------------------------------------------------------------
            for opt = {'p', 'c'}
                ot = opt{1};

                if iscell(data_T1.opt_type)
                    sub1 = data_T1(strcmp(data_T1.opt_type, ot), :);
                    sub2 = data_T2(strcmp(data_T2.opt_type, ot), :);
                else
                    sub1 = data_T1(data_T1.opt_type == ot, :);
                    sub2 = data_T2(data_T2.opt_type == ot, :);
                end

                if isempty(sub1) || isempty(sub2)
                    continue
                end

                % Strikes present in BOTH maturities (no extrapolation)
                K_union = intersect(sub1.K, sub2.K);
                if isempty(K_union)
                    continue
                end

                n_K = numel(K_union);

                % Total variance grids
                IV1 = interp1(sub1.K, sub1.IV, K_union, 'linear', NaN);
                IV2 = interp1(sub2.K, sub2.IV, K_union, 'linear', NaN);

                TV1 = IV1.^2 .* tau1;   % total variance at T1
                TV2 = IV2.^2 .* tau2;   % total variance at T2

                % Linear interpolation of total variance → no arbitrage
                TV_i = TV1 + w .* (TV2 - TV1);

                % Back to IV
                IV_i = sqrt(TV_i ./ tau_vix);

                % Mask invalid
                valid = ~isnan(IV_i) & TV_i > 0;
                if ~any(valid)
                    continue
                end

                K_v  = K_union(valid);
                IV_v = IV_i(valid);
                nv   = sum(valid);

                % Build rows
                new_rows              = table();
                new_rows.t            = repmat(t_now,   nv, 1);
                new_rows.T            = repmat(T_vix,   nv, 1);
                new_rows.tau_d        = repmat(round(tau_vix * 365), nv, 1);
                new_rows.tau          = repmat(tau_vix, nv, 1);

                if iscell(data_T1.opt_type)
                    new_rows.opt_type = repmat({ot}, nv, 1);
                else
                    new_rows.opt_type = repmat(string(ot), nv, 1);
                end

                new_rows.K            = K_v;
                new_rows.IV           = IV_v;
                new_rows.r            = repmat(r_i,         nv, 1);
                new_rows.P            = repmat(P_i,         nv, 1);
                new_rows.F            = repmat(F_i,         nv, 1);
                new_rows.divyield     = repmat(dy_i,        nv, 1);
                new_rows.under_mid    = repmat(under_mid_i, nv, 1);
                new_rows.under_bid    = repmat(under_bid_i, nv, 1);
                new_rows.under_ask    = repmat(under_ask_i, nv, 1);

                % --- BSM prices from interpolated IV -----------------
                mid_v = bsm_price(ot, F_i, K_v, tau_vix, P_i, IV_v);

                % bid / ask: interpolate the half-spread from the two
                % bracketing maturities, apply symmetrically around BSM mid
                mid1 = bsm_price(ot, data_T1.F(1), K_v, tau1, data_T1.P(1), IV1(valid));
                mid2 = bsm_price(ot, data_T2.F(1), K_v, tau2, data_T2.P(1), IV2(valid));

                hs1 = half_spread(sub1, K_v, mid1);
                hs2 = half_spread(sub2, K_v, mid2);
                hs_i = hs1 + w .* (hs2 - hs1);

                new_rows.mid          = mid_v;
                new_rows.bid          = max(0, mid_v - hs_i);
                new_rows.ask          = mid_v + hs_i;
                % Interpolation metadata
                new_rows.T1           = repmat(T1, nv, 1);
                new_rows.T2           = repmat(T2, nv, 1);
                new_rows.interp_w     = repmat(w,  nv, 1);

                day_out = [day_out; new_rows]; %#ok<AGROW>
            end
        end

        out_cells{i} = day_out;
    end

    % Concatenate all days
    SPX_interp = vertcat(out_cells{:});

    fprintf('Done. %d interpolated option records across %d trading days.\n', ...
            height(SPX_interp), n_days);
end


%==========================================================================
%  LOCAL HELPER FUNCTIONS
%==========================================================================

function dates = third_wednesdays_in_range(d_start, d_end)
% Return all 3rd Wednesdays of each month between d_start and d_end.
    dates  = NaT(0, 1);
    d_cur  = dateshift(d_start, 'start', 'month');
    while d_cur <= d_end
        tw = third_wednesday(d_cur);
        if tw >= d_start && tw <= d_end
            dates(end+1, 1) = tw; %#ok<AGROW>
        end
        d_cur = dateshift(d_cur, 'start', 'month', 'next');
    end
end


function tw = third_wednesday(any_date_in_month)
% 3rd Wednesday of the month containing any_date_in_month.
% weekday(): 1=Sun, 2=Mon, 3=Tue, 4=Wed, 5=Thu, 6=Fri, 7=Sat
    first = dateshift(any_date_in_month, 'start', 'month');
    dow   = weekday(first);              % day-of-week of 1st of month
    % days from 1st to the FIRST Wednesday of that month
    days_to_first_wed = mod(4 - dow, 7); % 4 = Wednesday
    first_wed = first + days(days_to_first_wed);
    tw        = first_wed + days(14);    % +2 weeks = 3rd Wednesday
end


function v = interp_scalar(v1, v2, w)
% Linear interpolation between two scalars.
    v = v1 + w * (v2 - v1);
end


function price = bsm_price(opt_type, F, K, tau, P, IV)
% Black-Scholes-Merton price using the forward (Black's formula).
%   opt_type : 'c' or 'p'
%   F        : forward price (scalar)
%   K        : strike vector  (n x 1)
%   tau      : time to maturity in years (scalar)
%   P        : discount factor  (scalar)
%   IV       : implied vol vector (n x 1)
%
%   price = P * [ phi * (F*N(phi*d1) - K*N(phi*d2)) ]
%   where phi = +1 for call, -1 for put

    if strcmp(opt_type, 'c')
        phi = 1;
    else
        phi = -1;
    end

    sigma_sqrt_t = IV .* sqrt(tau);
    d1 = (log(F ./ K) + 0.5 .* IV.^2 .* tau) ./ sigma_sqrt_t;
    d2 = d1 - sigma_sqrt_t;

    price = P .* phi .* (F .* normcdf(phi .* d1) - K .* normcdf(phi .* d2));
    price = max(price, 0);
end


function hs = half_spread(sub, K_target, mid_bsm)
% Compute half bid-ask spread at each target strike.
% Uses the MARKET bid and ask from sub (already filtered by opt_type).
% Falls back to the BSM mid * 0.02 (2%) if market data is missing.
%
%   sub       : table slice for one maturity / opt_type
%   K_target  : (n x 1) strikes we want the spread at
%   mid_bsm   : (n x 1) BSM mid prices at those strikes (fallback base)

    n  = numel(K_target);
    hs = nan(n, 1);

    for k = 1:n
        idx = find(sub.K == K_target(k), 1);
        if ~isempty(idx) && ~isnan(sub.bid(idx)) && ~isnan(sub.ask(idx)) ...
                         && sub.ask(idx) > sub.bid(idx)
            hs(k) = 0.5 * (sub.ask(idx) - sub.bid(idx));
        else
            % Fallback: 2% of BSM mid price
            hs(k) = 0.02 * max(mid_bsm(k), 0);
        end
    end
end